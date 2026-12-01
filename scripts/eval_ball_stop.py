"""Quantitative evaluation of ball stop policies, side by side.

Every policy sees the same set of balls: a grid of lateral aim offsets
(default -1.5 .. 1.5 m in 0.1 m steps, the offset of the ball's path at the
robot, perpendicular to it) times the ball types of the curriculum stages 0-3:

The ball starts within +/- --bearing-deg (default 45, the bearing of stage 3)
of the robot's heading, drawn uniformly per ball and stored per ball.

  normal  2-4 m away, arrives with 0.5-2 m/s   (stages 0-3)
  far     4-6 m away, arrives with 1.5-3 m/s   (stage 3)
  loft    like normal, launched 10-25 deg up, 1.2-1.5x faster (stage 3)

Each env always gets the same (type, offset) cell and records its first
``--episodes-per-env`` episodes, so every cell gets the same number of
balls and fast-ending episodes are not over-counted. Everything else is as in
training: actor noise and delay, domain randomization (resampled at every
reset), arrival speed, ball friction and radius are drawn as usual. Random
pushes, ball respawns and distractor balls are off unless asked for.

An episode is "good" when the ball was stopped (contact + hold time) and is
not behind the robot's start line, the same measure as the curriculum.

Output (--out): episodes.csv (one row per ball), summary.json, and
success_vs_offset.png (good rate over the offset per ball type, one line per
policy, with 95 % Wilson intervals).

  .venv/bin/python scripts/eval_ball_stop.py \
      --policy gauss=logs/rsl_rl/piplus_amp_ball_stop/<run>/model_X.pt \
      --policy mix=logs/rsl_rl/piplus_amp_ball_stop/<run>/model_Y.pt
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

import src.tasks  # noqa: F401  (registers the tasks)
from src.tasks.amp_loco.config.piplus.ball_stop_env_cfg import BALL_BEHIND_TOL, BALL_NAME
from src.tasks.amp_loco.mdp.rewards import ball_behind_depth

BALL_TYPES = ("normal", "far", "loft")
_BS_IDLE, _BS_CONTACT = 0, 2


def _recorder(env: ManagerBasedRlEnv, env_ids, **_) -> dict[str, torch.Tensor]:
  """Curriculum term (runs at every reset, before the reset events): store the
  outcome of the episodes that just ended. Does nothing while
  ``env.eval_recording`` is False (e.g. during env.reset())."""
  rec = getattr(env, "eval_recording", False)
  if not rec or isinstance(env_ids, slice) or env_ids.numel() == 0 or not hasattr(env, "bs_success"):
    return {}
  ids = env_ids
  need = env.eval_counts[ids] < env.eval_episodes_per_env
  ids = ids[need]
  if ids.numel() == 0:
    return {}
  tm = env.termination_manager
  success = env.bs_success[ids]
  missed = env.bs_missed[ids]
  timeout = tm.get_term("time_out")[ids] & ~success & ~missed
  fell = ~success & ~missed & ~timeout
  depth = ball_behind_depth(env, env.scene[BALL_NAME], ids)
  behind = depth > BALL_BEHIND_TOL
  ball_speed = torch.norm(env.scene[BALL_NAME].data.root_link_lin_vel_w[ids, :2], dim=-1)
  env.eval_rows.append({
    "env": ids.cpu(),
    "success": success.cpu(),
    "good": (success & ~behind).cpu(),
    "not_behind": (~behind).cpu(),
    "contact": (env.bs_phase[ids] == _BS_CONTACT).cpu(),
    "missed": missed.cpu(),
    "fell": fell.cpu(),
    "timeout": timeout.cpu(),
    "launched": (env.bs_phase[ids] != _BS_IDLE).cpu(),
    "behind_depth": depth.cpu(),
    "end_ball_speed": ball_speed.cpu(),
    "length_s": (env.episode_length_buf[ids] * env.step_dt).cpu(),
    "bearing_deg": env.bs_spawn_bearing_deg[ids].cpu(),
  })
  env.eval_counts[ids] += 1
  return {}


def _wilson(k: np.ndarray, n: np.ndarray, z: float = 1.96) -> tuple[np.ndarray, np.ndarray]:
  n = np.maximum(n, 1)
  p = k / n
  den = 1 + z**2 / n
  c = (p + z**2 / (2 * n)) / den
  h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
  return c - h, c + h


def build_env(args) -> tuple[RslRlVecEnvWrapper, dict, list[tuple[str, float]]]:
  offsets = np.round(np.arange(args.offset_min, args.offset_max + 1e-9, args.offset_step), 4)
  types = [t for t in args.types.split(",") if t]
  for t in types:
    if t not in BALL_TYPES:
      raise ValueError(f"unknown ball type {t!r}, use {BALL_TYPES}")
  cells = [(t, float(o)) for t in types for o in offsets]
  num_envs = len(cells) * args.envs_per_cell

  cfg = load_env_cfg(args.task)
  cfg.scene.num_envs = num_envs
  # Same balls for every policy: no aim curriculum, the cell sets type and offset.
  cfg.curriculum.pop("ball_aim_std", None)
  cfg.curriculum["eval_recorder"] = CurriculumTermCfg(func=_recorder, params={})
  reset_ball = cfg.events["reset_ball"].params
  reset_ball["far_prob"] = 0.0
  reset_ball["spawn_bearing_deg"] = args.bearing_deg
  if not args.robustness:
    reset_ball["respawn_prob"] = 0.0
    reset_ball["distractor_prob"] = 0.0
  cfg.events["ball_stop_cycle"].params["loft_prob"] = 0.0
  if not args.pushes:
    cfg.events.pop("push_robot", None)
  # Domain randomization drawn anew for every ball (not once per env).
  for name, ev in cfg.events.items():
    if ev.mode == "startup" and name != "init_motion_loader":
      ev.mode = "reset"

  env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
  # Step-count curricula (bearing, pushes, ...) at their final stage.
  env.common_step_counter = 10**9
  dev = env.device
  cell_of_env = torch.arange(num_envs, device=dev) % len(cells)
  type_idx = torch.tensor([BALL_TYPES.index(t) for t, _ in cells], device=dev)[cell_of_env]
  env.bs_force_offset = torch.tensor([o for _, o in cells], device=dev)[cell_of_env]
  env.bs_force_far = type_idx == BALL_TYPES.index("far")
  env.bs_force_loft = type_idx == BALL_TYPES.index("loft")
  env.eval_cell = cell_of_env.cpu()
  env.eval_episodes_per_env = args.episodes_per_env

  agent_cfg = load_rl_cfg(args.task)
  wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner_cfg = asdict(agent_cfg)
  if "amp_motion_files" in runner_cfg:
    runner_cfg["amp_preload"] = False
  return wrapped, runner_cfg, cells


def _load_actor(runner, path: str) -> None:
  """Load the actor, its std and the actor obs normalizer of a checkpoint.

  The eval needs only these. Older runs have another critic input (e.g. 784
  instead of 788) and cannot be loaded with runner.load(); their actor input
  must match the current env.
  """
  ckpt = torch.load(path, map_location=runner.device, weights_only=False)
  model = runner.alg.policy
  own = model.state_dict()
  actor = {k: v for k, v in ckpt["model_state_dict"].items() if k.startswith("actor.") or k == "std"}
  for k, v in actor.items():
    if k not in own or own[k].shape != v.shape:
      raise RuntimeError(f"{path}: actor key {k} {tuple(v.shape)} does not fit the env {tuple(own[k].shape) if k in own else None}")
  model.load_state_dict(actor, strict=False)
  if runner.empirical_normalization:
    runner.obs_normalizer.load_state_dict(ckpt["obs_norm_state_dict"])


def evaluate(wrapped: RslRlVecEnvWrapper, runner_cfg: dict, task: str, path: str, args) -> list[dict]:
  env: ManagerBasedRlEnv = wrapped.unwrapped
  runner_cls = load_runner_cls(task) or MjlabOnPolicyRunner
  runner = runner_cls(wrapped, copy.deepcopy(runner_cfg), device=args.device)
  _load_actor(runner, path)
  policy = runner.get_inference_policy(device=args.device)

  torch.manual_seed(args.seed)
  np.random.seed(args.seed)
  env.eval_recording = False
  env.eval_rows = []
  env.eval_counts = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
  obs, _ = wrapped.reset()
  env.eval_recording = True
  t0 = time.time()
  step = 0
  with torch.no_grad():
    while int((env.eval_counts < args.episodes_per_env).sum()) > 0 and step < args.max_steps:
      obs, _, _, _ = wrapped.step(policy(obs))
      step += 1
      if step % 250 == 0:
        done = int((env.eval_counts >= args.episodes_per_env).sum())
        print(f"  step {step}: {done}/{env.num_envs} envs done ({time.time() - t0:.0f} s)", flush=True)
  env.eval_recording = False
  left = int((env.eval_counts < args.episodes_per_env).sum())
  if left:
    print(f"[WARN] {left} envs did not finish within --max-steps={args.max_steps}")
  return env.eval_rows


def to_table(rows: list[dict], cell_of_env: torch.Tensor, cells, label: str) -> list[dict]:
  out = []
  for r in rows:
    for i in range(r["env"].numel()):
      e = int(r["env"][i])
      t, o = cells[int(cell_of_env[e])]
      row = {"policy": label, "type": t, "offset": o}
      for k, v in r.items():
        if k == "env":
          continue
        x = v[i].item()
        row[k] = round(x, 4) if isinstance(x, float) else int(x)
      out.append(row)
  return out


def summarize(table: list[dict], labels: list[str]) -> dict:
  metrics = ("good", "success", "not_behind", "missed", "fell", "timeout")
  summary: dict = {}
  for lab in labels:
    rows = [r for r in table if r["policy"] == lab]
    s: dict = {"n": len(rows)}
    for m in metrics:
      s[m] = float(np.mean([r[m] for r in rows])) if rows else float("nan")
    s["per_type"] = {}
    for t in BALL_TYPES:
      tr = [r for r in rows if r["type"] == t]
      if tr:
        s["per_type"][t] = {"n": len(tr), **{m: float(np.mean([r[m] for r in tr])) for m in metrics}}
    s["per_abs_offset"] = {}
    for lo, hi in ((0.0, 0.3), (0.3, 0.6), (0.6, 0.9), (0.9, 1.2), (1.2, 1.51)):
      br = [r for r in rows if lo <= abs(r["offset"]) < hi]
      if br:
        s["per_abs_offset"][f"{lo:.1f}-{min(hi, 1.5):.1f}"] = {
          "n": len(br), "good": float(np.mean([r["good"] for r in br]))
        }
    s["per_abs_bearing_deg"] = {}
    for lo, hi in ((0.0, 15.0), (15.0, 30.0), (30.0, 45.01)):
      br = [r for r in rows if lo <= abs(r["bearing_deg"]) < hi]
      if br:
        s["per_abs_bearing_deg"][f"{lo:.0f}-{min(hi, 45.0):.0f}"] = {
          "n": len(br), "good": float(np.mean([r["good"] for r in br]))
        }
    summary[lab] = s
  return summary


def plot(table: list[dict], labels: list[str], types: list[str], path: Path) -> None:
  import matplotlib

  matplotlib.use("Agg")
  import matplotlib.pyplot as plt

  panels = ["all", *types]
  fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.6), sharey=True)
  axes = np.atleast_1d(axes)
  for ax, panel in zip(axes, panels):
    for lab in labels:
      rows = [r for r in table if r["policy"] == lab and (panel == "all" or r["type"] == panel)]
      offs = np.array(sorted({r["offset"] for r in rows}))
      k = np.array([sum(r["good"] for r in rows if r["offset"] == o) for o in offs], dtype=float)
      n = np.array([sum(1 for r in rows if r["offset"] == o) for o in offs], dtype=float)
      lo, hi = _wilson(k, n)
      ax.plot(offs, k / np.maximum(n, 1), marker=".", label=lab)
      ax.fill_between(offs, lo, hi, alpha=0.2)
    ax.set_title(panel)
    ax.set_xlabel("aim offset at the robot (m)")
    ax.grid(alpha=0.3)
  axes[0].set_ylabel("good rate (stopped, not behind)")
  axes[0].set_ylim(0, 1)
  axes[-1].legend()
  fig.tight_layout()
  fig.savefig(path, dpi=130)


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--policy", action="append", required=True, help="LABEL=path/to/model_X.pt (repeat)")
  p.add_argument("--task", default="PiPlus-AMP-BallStop", help="Task of the env (the obs are the same in all ball stop variants)")
  p.add_argument("--offset-min", type=float, default=-1.5)
  p.add_argument("--offset-max", type=float, default=1.5)
  p.add_argument("--offset-step", type=float, default=0.1)
  p.add_argument("--types", default=",".join(BALL_TYPES), help="comma list of normal,far,loft")
  p.add_argument("--bearing-deg", type=float, default=45.0, help="ball start direction: uniform in +/- this (deg)")
  p.add_argument("--envs-per-cell", type=int, default=25)
  p.add_argument("--episodes-per-env", type=int, default=2)
  p.add_argument("--max-steps", type=int, default=3000)
  p.add_argument("--robustness", action="store_true", help="keep ball respawns and distractor balls")
  p.add_argument("--pushes", action="store_true", help="keep random pushes")
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--device", default="cuda:0")
  p.add_argument("--out", default=None, help="output dir (default logs/eval_ball_stop/<time>)")
  args = p.parse_args()

  policies = []
  for spec in args.policy:
    label, _, path = spec.partition("=")
    if not path:
      label, path = Path(spec).parent.name + "/" + Path(spec).stem, spec
    if not Path(path).exists():
      raise FileNotFoundError(path)
    policies.append((label, path))

  out = Path(args.out or f"logs/eval_ball_stop/{time.strftime('%Y-%m-%d_%H-%M-%S')}")
  out.mkdir(parents=True, exist_ok=True)

  wrapped, runner_cfg, cells = build_env(args)
  env = wrapped.unwrapped
  n_ep = len(cells) * args.envs_per_cell * args.episodes_per_env
  print(f"[INFO] {len(cells)} cells x {args.envs_per_cell * args.episodes_per_env} balls = {n_ep} balls per policy")

  table: list[dict] = []
  for label, path in policies:
    print(f"[INFO] {label}: {path}")
    rows = evaluate(wrapped, runner_cfg, args.task, path, args)
    table += to_table(rows, env.eval_cell, cells, label)

  labels = [lab for lab, _ in policies]
  with open(out / "episodes.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
    w.writeheader()
    w.writerows(table)
  summary = summarize(table, labels)
  summary["_config"] = {**vars(args), "policies": dict(policies)}
  with open(out / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)
  types = [t for t in args.types.split(",") if t]
  plot(table, labels, types, out / "success_vs_offset.png")

  print(f"\n{'policy':<16}{'n':>6}{'good':>8}{'success':>9}{'notbeh':>8}{'missed':>8}{'fell':>7}{'tout':>7}")
  for lab in labels:
    s = summary[lab]
    print(f"{lab:<16}{s['n']:>6}{s['good']:>8.3f}{s['success']:>9.3f}{s['not_behind']:>8.3f}"
          f"{s['missed']:>8.3f}{s['fell']:>7.3f}{s['timeout']:>7.3f}")
    for t, st in s["per_type"].items():
      print(f"  {t:<14}{st['n']:>6}{st['good']:>8.3f}")
    for b, st in s["per_abs_offset"].items():
      print(f"  |off| {b:<8}{st['n']:>6}{st['good']:>8.3f}")
    for b, st in s["per_abs_bearing_deg"].items():
      print(f"  |dir| {b + ' deg':<8}{st['n']:>6}{st['good']:>8.3f}")
  print(f"\n[INFO] results in {out}")
  env.close()


if __name__ == "__main__":
  main()
