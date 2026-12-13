"""Quantitative evaluation of ball stop policies, side by side.

Every policy sees the same set of balls.

Stop balls: a grid of aim offsets (default -1.2 .. 1.2 m in 0.1 m steps)
times the ball types of the curriculum:

  normal  2-4 m away, arrives with 0.5-2 m/s
  far     4-6 m away, arrives with 1.5-3 m/s
  loft    like normal, launched 10-25 deg up, 1.2-1.5x faster

The ball path is computed as in training (ball_stop_cycle with
aim_on_start_line=True): the aim offset is where the ball crosses the line
under the robot (through its start position, perpendicular to its start
heading), from any start direction. The start direction is uniform in
+/- --bearing-deg (default 60, stage 4).

Ignore balls (--ignore-envs, default 300 envs): balls in front of the robot
that roll away or across (as in stage 4). The robot should stand still.

Each env always gets the same cell (type, offset) and records its first
``--episodes-per-env`` episodes, so every cell gets the same number of balls.
Everything else is as in training: actor noise and delay, domain
randomization (drawn anew at every reset), arrival speed, ball friction and
radius. Random pushes, ball respawns and distractor balls are off unless
asked for.

Metrics

  stop balls
    good       ball stopped (contact + hold time) and not behind the start
               line (the curriculum measure)
    missed     ball rolled past / stopped before the robot
    fell       robot fell
    centered   good and |ball lateral offset| <= --center-tol at the end
    in_range   good and the ball lies BALL_END_FWD_RANGE in front of the robot
    pc_dist    robot path length after the first contact (m)
    good per ball type, per |crossing offset| and per |start direction|
  ignore balls
    still      robot stayed within --still-tol of its start position the
               whole episode and did not fall
    max_disp   largest distance from the start position (mean, p90; m)
    fell       robot fell

Output (--out): episodes.csv (one row per ball), summary.json, and
success_vs_offset.png (good rate over the crossing offset per ball type, one
line per policy, with 95 % Wilson intervals).

  .venv/bin/python scripts/eval_ball_stop.py \\
      --policy a=logs/rsl_rl/piplus_amp_ball_stop/<run>/model_X.pt \\
      --policy b=logs/rsl_rl/piplus_amp_ball_stop/<run>/model_Y.pt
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
from src.tasks.amp_loco.config.piplus.ball_stop_env_cfg import (
  BALL_BEHIND_TOL,
  BALL_END_FWD_RANGE,
  BALL_NAME,
)
from src.tasks.amp_loco.mdp.rewards import ball_behind_depth

STOP_TYPES = ("normal", "far", "loft")
_BS_IDLE, _BS_CONTACT = 0, 2
OFFSET_BINS = ((0.0, 0.4), (0.4, 0.8), (0.8, 1.21))
BEARING_BINS = ((0.0, 20.0), (20.0, 40.0), (40.0, 60.01))


# --- recording ----------------------------------------------------------------


def _ball_in_robot_frame(env: ManagerBasedRlEnv) -> tuple[torch.Tensor, torch.Tensor]:
  """Ball position in the robot's heading frame (all envs): fwd, lat (m,
  from the base; lat > 0 = left)."""
  robot = env.scene["robot"]
  yaw = robot.data.heading_w
  cos, sin = torch.cos(yaw), torch.sin(yaw)
  d = env.scene[BALL_NAME].data.root_link_pos_w[:, :2] - robot.data.root_link_pos_w[:, :2]
  return d[:, 0] * cos + d[:, 1] * sin, -d[:, 0] * sin + d[:, 1] * cos


def _ball_path_on_start_line(env: ManagerBasedRlEnv, ids: torch.Tensor):
  """Where the launched ball's path crosses the start line (lateral offset
  from the start position, m, > 0 = left) and its angle to the start heading
  (deg, 0 = straight at the robot from the front)."""
  o, d = env.bs_launch_origin[ids], env.bs_launch_dir[ids]
  s, fwd = env.bs_start_xy[ids], env.bs_start_fwd[ids]
  lat = torch.stack([-fwd[:, 1], fwd[:, 0]], dim=-1)
  d_fwd = (d * fwd).sum(-1)
  safe = torch.where(d_fwd.abs() < 1e-6, torch.full_like(d_fwd, -1e-6), d_fwd)
  t = ((s - o) * fwd).sum(-1) / safe
  cross = ((o + d * t.unsqueeze(-1) - s) * lat).sum(-1)
  angle = torch.rad2deg(torch.atan2((d * lat).sum(-1), -d_fwd))
  return cross, angle


def _step_tracker(func):
  """Wraps a reward term that runs every step: tracks per env the robot's
  largest distance from its start position and its path length after the
  first contact (``env.eval_track``: [max_disp, pc_dist]). The rewards run
  before the resets of a step, so the last step counts too."""

  def wrapped(env, **kw):
    value = func(env, **kw)
    if getattr(env, "eval_recording", False) and hasattr(env, "bs_phase"):
      robot = env.scene["robot"].data
      disp = torch.norm(robot.root_link_pos_w[:, :2] - env.bs_start_xy, dim=-1)
      env.eval_track[:, 0] = torch.maximum(env.eval_track[:, 0], disp)
      speed = torch.norm(robot.root_link_lin_vel_w[:, :2], dim=-1)
      env.eval_track[:, 1] += (env.bs_phase == _BS_CONTACT).float() * speed * env.step_dt
    return value

  return wrapped


def _recorder(env: ManagerBasedRlEnv, env_ids, **_) -> dict[str, torch.Tensor]:
  """Curriculum term (runs at every reset, before the reset events): store the
  outcome of the episodes that just ended. Records nothing while
  ``env.eval_recording`` is False (e.g. during env.reset())."""
  if isinstance(env_ids, slice) or env_ids.numel() == 0 or not hasattr(env, "eval_track"):
    return {}
  track = env.eval_track[env_ids].clone()
  env.eval_track[env_ids] = 0.0
  if not getattr(env, "eval_recording", False) or not hasattr(env, "bs_success"):
    return {}
  need = env.eval_counts[env_ids] < env.eval_episodes_per_env
  ids, track = env_ids[need], track[need]
  if ids.numel() == 0:
    return {}
  success = env.bs_success[ids]
  missed = env.bs_missed[ids]
  timeout = env.termination_manager.get_term("time_out")[ids] & ~success & ~missed
  fell = ~success & ~missed & ~timeout
  behind = ball_behind_depth(env, env.scene[BALL_NAME], ids) > BALL_BEHIND_TOL
  good = success & ~behind
  fwd, lat = _ball_in_robot_frame(env)
  fwd, lat = fwd[ids], lat[ids]
  contact = env.bs_phase[ids] == _BS_CONTACT
  stop_ball = (env.bs_phase[ids] != _BS_IDLE) & ~env.bs_ignore[ids]
  cross, angle = _ball_path_on_start_line(env, ids)
  nan = torch.full_like(cross, float("nan"))
  env.eval_rows.append({
    "env": ids.cpu(),
    "bearing_deg": env.bs_spawn_bearing_deg[ids].cpu(),
    "cross_offset": torch.where(stop_ball, cross, nan).cpu(),
    "path_angle_deg": torch.where(stop_ball, angle, nan).cpu(),
    "good": good.cpu(),
    "success": success.cpu(),
    "missed": missed.cpu(),
    "fell": fell.cpu(),
    "timeout": timeout.cpu(),
    "end_ball_fwd": fwd.cpu(),
    "end_ball_lat": lat.cpu(),
    "centered": (good & (lat.abs() <= env.eval_center_tol)).cpu(),
    "in_range": (good & (fwd >= BALL_END_FWD_RANGE[0]) & (fwd <= BALL_END_FWD_RANGE[1])).cpu(),
    "pc_dist": torch.where(contact, track[:, 1], nan).cpu(),
    "max_disp": track[:, 0].cpu(),
    "still": ((track[:, 0] <= env.eval_still_tol) & ~fell).cpu(),
    "length_s": (env.episode_length_buf[ids] * env.step_dt).cpu(),
  })
  env.eval_counts[ids] += 1
  return {}


# --- env / policy --------------------------------------------------------------


def build_env(args):
  offsets = np.round(np.arange(args.offset_min, args.offset_max + 1e-9, args.offset_step), 4)
  types = [t for t in args.types.split(",") if t]
  for t in types:
    if t not in STOP_TYPES:
      raise ValueError(f"unknown ball type {t!r}, use {STOP_TYPES}")
  cells = [(t, float(o)) for t in types for o in offsets]
  n_stop = len(cells) * args.envs_per_cell
  num_envs = n_stop + args.ignore_envs

  cfg = load_env_cfg(args.task)
  cfg.scene.num_envs = num_envs
  # Same balls for every policy: no aim curriculum, the cell sets the ball.
  cfg.curriculum.pop("ball_aim_std", None)
  cfg.curriculum["eval_recorder"] = CurriculumTermCfg(func=_recorder, params={})
  reset_ball = cfg.events["reset_ball"].params
  reset_ball["far_prob"] = 0.0
  reset_ball["ignore_prob"] = 0.0  # set per env below (bs_force_ignore)
  reset_ball["spawn_bearing_deg"] = args.bearing_deg
  if not args.robustness:
    reset_ball["respawn_prob"] = 0.0
    reset_ball["distractor_prob"] = 0.0
  cycle = cfg.events["ball_stop_cycle"].params
  cycle["loft_prob"] = 0.0
  # Ball path as in training: the offset is the crossing point on the start line.
  cycle["aim_on_start_line"] = True
  if not args.pushes:
    cfg.events.pop("push_robot", None)
  # Domain randomization drawn anew for every ball (not once per env).
  for name, ev in cfg.events.items():
    if ev.mode == "startup" and name != "init_motion_loader":
      ev.mode = "reset"

  if "bs_post_contact_ball_speed" not in cfg.rewards:
    raise KeyError("the eval needs the bs_post_contact_ball_speed reward of the task")
  term = cfg.rewards["bs_post_contact_ball_speed"]
  term.func = _step_tracker(term.func)

  env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
  env.eval_track = torch.zeros(num_envs, 2, device=env.device)
  env.eval_center_tol = args.center_tol
  env.eval_still_tol = args.still_tol
  # Step-count curricula (bearing, pushes, ...) at their final stage.
  env.common_step_counter = 10**9
  dev = env.device
  # Envs [0, n_stop): stop-ball cells; [n_stop, num_envs): ignore balls (cell -1).
  cell_of_env = torch.full((num_envs,), -1, dtype=torch.long, device=dev)
  cell_of_env[:n_stop] = torch.arange(n_stop, device=dev) % len(cells)
  stop = cell_of_env >= 0
  cell = cell_of_env.clamp(min=0)
  type_of_cell = torch.tensor([STOP_TYPES.index(t) for t, _ in cells], device=dev)
  type_idx = torch.where(stop, type_of_cell[cell], -1)
  offset_of_cell = torch.tensor([o for _, o in cells], device=dev)
  env.bs_force_offset = torch.where(stop, offset_of_cell[cell], 0.0)
  env.bs_force_far = type_idx == STOP_TYPES.index("far")
  env.bs_force_loft = type_idx == STOP_TYPES.index("loft")
  env.bs_force_ignore = ~stop
  env.eval_episodes_per_env = args.episodes_per_env

  agent_cfg = load_rl_cfg(args.task)
  wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner_cfg = asdict(agent_cfg)
  if "amp_motion_files" in runner_cfg:
    runner_cfg["amp_preload"] = False
  return wrapped, runner_cfg, cells, cell_of_env.cpu()


def _load_actor(runner, path: str) -> None:
  """Load the actor, its std and the actor obs normalizer of a checkpoint.

  The eval needs only these. Older runs have another critic input and cannot
  be loaded with runner.load(); their actor input must match the current env.
  """
  ckpt = torch.load(path, map_location=runner.device, weights_only=False)
  model = runner.alg.policy
  own = model.state_dict()
  actor = {k: v for k, v in ckpt["model_state_dict"].items() if k.startswith("actor.") or k == "std"}
  for k, v in actor.items():
    if k not in own or own[k].shape != v.shape:
      raise RuntimeError(
        f"{path}: actor key {k} {tuple(v.shape)} does not fit the env "
        f"{tuple(own[k].shape) if k in own else None}"
      )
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
  env.eval_track.zero_()
  obs, _ = wrapped.reset()
  env.eval_track.zero_()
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


# --- tables / summary ---------------------------------------------------------


def to_table(rows: list[dict], cell_of_env: torch.Tensor, cells, label: str) -> list[dict]:
  out = []
  for r in rows:
    for i in range(r["env"].numel()):
      c = int(cell_of_env[int(r["env"][i])])
      t, o = cells[c] if c >= 0 else ("ignore", float("nan"))
      row = {"policy": label, "type": t, "offset": o}
      for k, v in r.items():
        if k == "env":
          continue
        x = v[i].item()
        row[k] = round(x, 4) if isinstance(x, float) else int(x)
      out.append(row)
  return out


def _mean(rows: list[dict], key: str) -> float:
  vals = [r[key] for r in rows if not (isinstance(r[key], float) and math.isnan(r[key]))]
  return float(np.mean(vals)) if vals else float("nan")


def summarize(table: list[dict], labels: list[str]) -> dict:
  summary: dict = {}
  for lab in labels:
    rows = [r for r in table if r["policy"] == lab and r["type"] != "ignore"]
    ign = [r for r in table if r["policy"] == lab and r["type"] == "ignore"]
    s: dict = {"n": len(rows)}
    for m in ("good", "missed", "fell", "centered", "in_range", "pc_dist"):
      s[m] = _mean(rows, m)
    s["per_type"] = {}
    for t in STOP_TYPES:
      tr = [r for r in rows if r["type"] == t]
      if tr:
        s["per_type"][t] = {"n": len(tr), "good": _mean(tr, "good")}
    s["per_abs_offset"] = {}
    for lo, hi in OFFSET_BINS:
      br = [r for r in rows if lo <= abs(r["offset"]) < hi]
      if br:
        s["per_abs_offset"][f"{lo:.1f}-{min(hi, 1.2):.1f}"] = {"n": len(br), "good": _mean(br, "good")}
    s["per_abs_bearing_deg"] = {}
    for lo, hi in BEARING_BINS:
      br = [r for r in rows if lo <= abs(r["bearing_deg"]) < hi]
      if br:
        s["per_abs_bearing_deg"][f"{lo:.0f}-{min(hi, 60.0):.0f}"] = {"n": len(br), "good": _mean(br, "good")}
    disp = np.array([r["max_disp"] for r in ign])
    s["ignore"] = {
      "n": len(ign),
      "still": _mean(ign, "still"),
      "max_disp_mean": float(disp.mean()) if len(disp) else float("nan"),
      "max_disp_p90": float(np.percentile(disp, 90)) if len(disp) else float("nan"),
      "fell": _mean(ign, "fell"),
    }
    summary[lab] = s
  return summary


def _wilson(k: np.ndarray, n: np.ndarray, z: float = 1.96) -> tuple[np.ndarray, np.ndarray]:
  n = np.maximum(n, 1)
  p = k / n
  den = 1 + z**2 / n
  c = (p + z**2 / (2 * n)) / den
  h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
  return c - h, c + h


def plot(table: list[dict], labels: list[str], types: list[str], path: Path) -> None:
  import matplotlib

  matplotlib.use("Agg")
  import matplotlib.pyplot as plt

  panels = ["all", *types]
  fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.6), sharey=True)
  axes = np.atleast_1d(axes)
  for ax, panel in zip(axes, panels):
    for lab in labels:
      rows = [
        r for r in table
        if r["policy"] == lab and r["type"] != "ignore" and (panel == "all" or r["type"] == panel)
      ]
      offs = np.array(sorted({r["offset"] for r in rows}))
      k = np.array([sum(r["good"] for r in rows if r["offset"] == o) for o in offs], dtype=float)
      n = np.array([sum(1 for r in rows if r["offset"] == o) for o in offs], dtype=float)
      lo, hi = _wilson(k, n)
      ax.plot(offs, k / np.maximum(n, 1), marker=".", label=lab)
      ax.fill_between(offs, lo, hi, alpha=0.2)
    ax.set_title(panel)
    ax.set_xlabel("crossing point on the start line (m)")
    ax.grid(alpha=0.3)
  axes[0].set_ylabel("good rate (stopped, not behind)")
  axes[0].set_ylim(0, 1)
  axes[-1].legend()
  fig.tight_layout()
  fig.savefig(path, dpi=130)


def print_summary(summary: dict, labels: list[str]) -> None:
  w = max(12, *(len(lab) for lab in labels)) + 2

  def table(title: str, cols) -> None:
    print(f"\n{title}")
    print(f"{'policy':<{w}}" + "".join(f"{c:>10}" for c, _ in cols))
    for lab in labels:
      print(f"{lab:<{w}}" + "".join(f"{f(summary[lab]):>10.3f}" for _, f in cols))

  table("stop balls", [
    ("good", lambda s: s["good"]),
    ("missed", lambda s: s["missed"]),
    ("fell", lambda s: s["fell"]),
    ("centered", lambda s: s["centered"]),
    ("in_range", lambda s: s["in_range"]),
    ("pc_dist", lambda s: s["pc_dist"]),
  ])
  s0 = summary[labels[0]]
  table("good per ball type", [(t, lambda s, t=t: s["per_type"][t]["good"]) for t in s0["per_type"]])
  table("good per |crossing offset| (m)",
        [(b, lambda s, b=b: s["per_abs_offset"][b]["good"]) for b in s0["per_abs_offset"]])
  table("good per |start direction| (deg)",
        [(b, lambda s, b=b: s["per_abs_bearing_deg"][b]["good"]) for b in s0["per_abs_bearing_deg"]])
  if s0["ignore"]["n"]:
    table("ignore balls (robot should stand)", [
      ("still", lambda s: s["ignore"]["still"]),
      ("disp_mean", lambda s: s["ignore"]["max_disp_mean"]),
      ("disp_p90", lambda s: s["ignore"]["max_disp_p90"]),
      ("fell", lambda s: s["ignore"]["fell"]),
    ])


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--policy", action="append", required=True, help="LABEL=path/to/model_X.pt (repeat)")
  p.add_argument("--task", default="PiPlus-AMP-BallStop")
  p.add_argument("--offset-min", type=float, default=-1.2)
  p.add_argument("--offset-max", type=float, default=1.2)
  p.add_argument("--offset-step", type=float, default=0.1)
  p.add_argument("--types", default=",".join(STOP_TYPES), help="comma list of normal,far,loft")
  p.add_argument("--bearing-deg", type=float, default=60.0, help="stop-ball start direction: uniform in +/- this (deg)")
  p.add_argument("--envs-per-cell", type=int, default=25)
  p.add_argument("--ignore-envs", type=int, default=300, help="envs with ignore balls (0 = none)")
  p.add_argument("--episodes-per-env", type=int, default=2)
  p.add_argument("--max-steps", type=int, default=3000)
  p.add_argument("--robustness", action="store_true", help="keep ball respawns and distractor balls")
  p.add_argument("--pushes", action="store_true", help="keep random pushes")
  p.add_argument("--center-tol", type=float, default=0.2, help="'centered': |ball lateral offset| at the end <= this (m)")
  p.add_argument("--still-tol", type=float, default=0.25, help="ignore balls: 'still' = max distance from start <= this (m)")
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

  wrapped, runner_cfg, cells, cell_of_env = build_env(args)
  env = wrapped.unwrapped
  n_stop = len(cells) * args.envs_per_cell * args.episodes_per_env
  n_ign = args.ignore_envs * args.episodes_per_env
  print(f"[INFO] per policy: {n_stop} stop balls ({len(cells)} cells), {n_ign} ignore balls")

  table: list[dict] = []
  for label, path in policies:
    print(f"[INFO] {label}: {path}")
    rows = evaluate(wrapped, runner_cfg, args.task, path, args)
    table += to_table(rows, cell_of_env, cells, label)

  labels = [lab for lab, _ in policies]
  with open(out / "episodes.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
    w.writeheader()
    w.writerows(table)
  summary = summarize(table, labels)
  summary["_config"] = {**vars(args), "policies": dict(policies)}
  with open(out / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)
  plot(table, labels, [t for t in args.types.split(",") if t], out / "success_vs_offset.png")

  print_summary(summary, labels)
  print(f"\n[INFO] results in {out}")
  env.close()


if __name__ == "__main__":
  main()
