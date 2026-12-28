"""ONE-OFF viewer: show the aux head predictions of a kick checkpoint in viser.

Not part of the repo (do not commit). It runs scripts/play.py with a viewer
subclass. Every frame it draws, in the world frame:
  magenta sphere : predicted ball position now
  white sphere   : true ball position now (target of the head, same obs time)
  orange sphere  : predicted ball position in 0.3 s
  yellow sphere  : true ball position in 0.3 s (straight line)
  cyan arrow     : predicted ball velocity (length = 0.3 s of travel)
  green arrow    : true ball velocity
Turn on "Debug visualization" in the viser GUI if you do not see them.

Usage: same arguments as scripts/play.py, for example
  python tmp_play_aux_viz.py PiPlus-AMP-Kick-DA --checkpoint-file X --num-envs 1 --viewer viser
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))
import play as P  # noqa: E402

from mjlab.utils.lab_api.math import quat_apply  # noqa: E402
from rsl_rl.modules.aux_head import actor_features  # noqa: E402


class AuxVizViewer(P.ViserPlayViewer):
  def __init__(self, env, policy, *args, **kwargs):
    # The inference policy closes over the runner. Take the runner from there.
    runner = None
    for cell in policy.__closure__ or ():
      if hasattr(cell.cell_contents, "alg"):
        runner = cell.cell_contents
    if runner is None or getattr(runner.alg, "aux_head", None) is None:
      raise RuntimeError("No aux head in the runner (aux_loss_coef is 0?).")
    self._runner = runner
    self._last_obs = None
    self._draw_count = 0

    def wrapped(obs):
      self._last_obs = obs
      return policy(obs)

    super().__init__(env, wrapped, *args, **kwargs)
    # The viewer turns debug visualization on in setup(), so nothing to enable.
    uw = env.unwrapped
    orig = uw.update_visualizers

    def update(visualizer):
      orig(visualizer)
      try:
        self._draw(visualizer)
      except Exception as exc:  # keep the viewer alive
        if self._draw_count % 200 == 0:
          print(f"[AUX-VIZ] draw failed: {exc!r}", flush=True)
        self._draw_count += 1

    uw.update_visualizers = update
    print("[AUX-VIZ] aux head found, predictions are drawn", flush=True)

  def _draw(self, vis) -> None:
    obs = self._last_obs
    if obs is None:
      return
    runner = self._runner
    head = runner.alg.aux_head
    policy = runner.alg.policy
    uw = self.env.unwrapped
    idx = self._scene.env_idx

    with torch.no_grad():
      x = obs["actor"]
      if runner.cfg["empirical_normalization"]:
        x = runner.obs_normalizer(x)
      std = torch.sqrt(head.target_var).clamp(min=head.min_std)
      # The policy step for this obs is done: use its trunk features.
      features = policy.last_features if policy.is_sequence else actor_features(policy, x)
      if features is None:
        return
      pred = head(features) * std + head.target_mean
      true, mask = head.split(obs["aux"])

    cols = {name: (s, e) for name, s, e in head._target_cols()}
    # The head predicts the correction of the sensed ball position.
    s, e = cols["ball_pos_b"]
    pred[:, s:e] = runner.aux_residual.to_value("ball_pos_b", pred[:, s:e], obs["actor"])
    robot = uw.scene["robot"]
    body_ids, _ = robot.find_bodies("torso_link")
    pos_w = robot.data.body_link_pos_w[idx, body_ids[0]]
    quat_w = robot.data.body_link_quat_w[idx, body_ids[0]][None]

    def pos(v):  # torso-frame position -> world
      return (quat_apply(quat_w, v[None])[0] + pos_w).cpu().numpy()

    def vec(v):  # torso-frame vector -> world
      return quat_apply(quat_w, v[None])[0].cpu().numpy()

    def part(t, name):
      s, e = cols[name]
      return t[idx, s:e]

    if mask[idx, cols["ball_pos_b"][0]] < 0.5:
      return  # no valid ball target (too far or just spawned)

    p_now, t_now = pos(part(pred, "ball_pos_b")), pos(part(true, "ball_pos_b"))
    has_fut = "ball_pos_future_b" in cols
    if has_fut:
      p_fut, t_fut = pos(part(pred, "ball_pos_future_b")), pos(part(true, "ball_pos_future_b"))
    p_vel, t_vel = vec(part(pred, "ball_lin_vel_b")), vec(part(true, "ball_lin_vel_b"))

    vis.add_sphere(t_now, 0.03, (1.0, 1.0, 1.0, 0.9), label="true ball now")
    vis.add_sphere(p_now, 0.07, (1.0, 0.1, 1.0, 0.6), label="pred ball now")
    if has_fut:
      vis.add_sphere(t_fut, 0.03, (1.0, 0.95, 0.2, 0.9), label="true ball +0.3s")
      vis.add_sphere(p_fut, 0.07, (1.0, 0.55, 0.0, 0.6), label="pred ball +0.3s")
    vis.add_arrow(t_now, t_now + 0.3 * t_vel, (0.2, 1.0, 0.2, 0.9), width=0.02, label="true vel")
    vis.add_arrow(p_now, p_now + 0.3 * p_vel, (0.0, 0.9, 1.0, 0.9), width=0.02, label="pred vel")

    self._draw_count += 1
    if self._draw_count % 100 == 1:
      e_now = float(((p_now - t_now) ** 2).sum() ** 0.5)
      e_fut = float(((p_fut - t_fut) ** 2).sum() ** 0.5) if has_fut else float("nan")
      e_vel = float(((p_vel - t_vel) ** 2).sum() ** 0.5)
      print(
        f"[AUX-VIZ] error now {e_now:.2f} m, +0.3s {e_fut:.2f} m, velocity {e_vel:.2f} m/s"
        f" | true speed {float((t_vel**2).sum() ** 0.5):.2f} m/s",
        flush=True,
      )


P.ViserPlayViewer = AuxVizViewer

if __name__ == "__main__":
  P.main()
