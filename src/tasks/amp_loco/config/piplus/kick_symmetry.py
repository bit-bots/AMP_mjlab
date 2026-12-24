"""Left/right mirror symmetry for the Pi Plus kick task (PPO data augmentation
and mirror loss).

Ported from piplus_amp_mjlab (booster_mjlab/tasks/velocity/mdp/observations.py,
``augment_symmetries_piplus``). The mirror is a reflection across the robot's
sagittal (XZ) plane: y -> -y. Each term is in a frame that has its xz-plane on
the robot's sagittal plane (torso, base or base-yaw frame), so the same rule
applies to all terms:
  - polar vectors (positions, linear velocities, gravity, directions):
    (x, y, z) -> (x, -y, z),
  - axial vectors (angular velocities): (x, y, z) -> (-x, y, -z),
  - rotation matrices: R -> M R M, M = diag(1, -1, 1),
  - joints: swap each l_X <-> r_X joint and negate ALL joints. The Pi Plus XML
    mirrors each joint axis (see scripts/mirror_amp_motion.py, which uses the
    same rule for the AMP motion data),
  - left/right bodies: swap the pair, then apply the vector rule,
  - scalars without a side (kick intensity, kick phase): no change.

History layouts:
  - critic: time-major (``history_ordering="time"``), CRITIC_HISTORY_STEPS
    frames of all terms: [frame_0 terms, frame_1 terms, ...],
  - actor: term-major, each term with its own history (``actor_term_history_steps``:
    BALL_HISTORY_STEPS for the ball position, ACTOR_PROPRIO_HISTORY_STEPS for
    the other terms): [term_0 steps, term_1 steps, ...], oldest step first.
The mirror applies to each step of each term. ``_check_kick_obs_layout``
compares the layout below with the env and raises an error on a mismatch.

The rsl_rl copy in this repo calls the function as
``func(obs=tensor, actions=tensor, env=env, obs_type="policy" | "critic")``.
"""

from __future__ import annotations

from typing import Callable

import torch

from src.tasks.amp_loco.config.piplus.env_cfgs import AMP_BODY_NAMES
from src.tasks.amp_loco.config.piplus.kick_env_cfg import (
  CRITIC_HISTORY_STEPS,
  actor_term_history_steps,
)

# Joint order of the env (robot entity) and of the AMP motion data.
PIPLUS_JOINT_NAMES: tuple[str, ...] = (
  "r_shoulder_pitch_joint", "r_shoulder_roll_joint", "r_upper_arm_joint", "r_elbow_joint",
  "l_shoulder_pitch_joint", "l_shoulder_roll_joint", "l_upper_arm_joint", "l_elbow_joint",
  "r_hip_pitch_joint", "r_hip_roll_joint", "r_thigh_joint", "r_calf_joint",
  "r_ankle_pitch_joint", "r_ankle_roll_joint",
  "l_hip_pitch_joint", "l_hip_roll_joint", "l_thigh_joint", "l_calf_joint",
  "l_ankle_pitch_joint", "l_ankle_roll_joint",
)
JOINT_DIM = len(PIPLUS_JOINT_NAMES)
NUM_BODIES = len(AMP_BODY_NAMES)


def _lr_swap_index(names: tuple[str, ...]) -> tuple[int, ...]:
  """Index map that swaps each l_X name with its r_X name (central names stay)."""
  index = []
  for name in names:
    if name.startswith("l_"):
      index.append(names.index("r_" + name[2:]))
    elif name.startswith("r_"):
      index.append(names.index("l_" + name[2:]))
    else:
      index.append(names.index(name))
  return tuple(index)


JOINT_MIRROR_INDEX = _lr_swap_index(PIPLUS_JOINT_NAMES)
# All 20 joints change sign (mirrored joint axes in piplus.xml).
JOINT_MIRROR_SIGN = (-1.0,) * JOINT_DIM
BODY_MIRROR_INDEX = _lr_swap_index(tuple(AMP_BODY_NAMES))

_POLAR = (1.0, -1.0, 1.0)
_AXIAL = (-1.0, 1.0, -1.0)
# robot_body_ori_b keeps the first two columns of R, row-major:
# [R00, R01, R10, R11, R20, R21]. M R M negates R_ij when exactly one of i, j
# is the y axis (index 1).
_ROT_2COL = (1.0, -1.0, -1.0, 1.0, 1.0, -1.0)

# Expected (term name, dim per frame) of each group.
KICK_ACTOR_TERMS: tuple[tuple[str, int], ...] = (
  ("base_ang_vel", 3),
  ("projected_gravity", 3),
  ("joint_pos", JOINT_DIM),
  ("joint_vel", JOINT_DIM),
  ("actions", JOINT_DIM),
  ("ball_pos_b", 3),
  ("kick_dir_b", 2),
  ("kick_intensity", 1),
)
KICK_CRITIC_TERMS: tuple[tuple[str, int], ...] = (
  ("base_ang_vel", 3),
  ("projected_gravity", 3),
  ("joint_pos", JOINT_DIM),
  ("joint_vel", JOINT_DIM),
  ("actions", JOINT_DIM),
  ("base_lin_vel", 3),
  ("body_pos_b", 3 * NUM_BODIES),
  ("body_ori_b", 6 * NUM_BODIES),
  ("ball_pos_b", 3),
  ("ball_lin_vel_b", 3),
  ("kick_state", 2),
  ("kick_dir_b", 2),
  ("kick_intensity", 1),
)


# Actor layout: (term name, dim per step, history steps), term-major.
KICK_ACTOR_LAYOUT: tuple[tuple[str, int, int], ...] = tuple(
  (name, dim, actor_term_history_steps(name)) for name, dim in KICK_ACTOR_TERMS
)
KICK_ACTOR_OBS_DIM = sum(dim * hist for _, dim, hist in KICK_ACTOR_LAYOUT)


def actor_term_slice(term_name: str) -> tuple[int, int, int]:
  """Start column, history steps and dim per step of an actor term in the
  flat (term-major) actor observation."""
  start = 0
  for name, dim, hist in KICK_ACTOR_LAYOUT:
    if name == term_name:
      return start, hist, dim
    start += dim * hist
  raise KeyError(f"No actor term '{term_name}'.")


def _sign(x: torch.Tensor, signs: tuple[float, ...]) -> torch.Tensor:
  return x * x.new_tensor(signs)


def mirror_joints(x: torch.Tensor) -> torch.Tensor:
  """Mirror a [N, 20] joint tensor (positions, velocities or actions)."""
  index = torch.as_tensor(JOINT_MIRROR_INDEX, device=x.device)
  return _sign(x[:, index], JOINT_MIRROR_SIGN)


def _mirror_bodies(x: torch.Tensor, per_body_signs: tuple[float, ...]) -> torch.Tensor:
  """Swap the left/right bodies of a [N, B * k] tensor and apply the signs."""
  k = len(per_body_signs)
  index = torch.as_tensor(BODY_MIRROR_INDEX, device=x.device)
  x = x.reshape(x.shape[0], NUM_BODIES, k)[:, index]
  return _sign(x, per_body_signs).reshape(x.shape[0], NUM_BODIES * k)


def _identity(x: torch.Tensor) -> torch.Tensor:
  return x


# Mirror rule per term. Frames (see mdp/observations.py and env_cfgs.py):
_TERM_MIRROR: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
  # IMU gyro in the base frame (axial vector).
  "base_ang_vel": lambda x: _sign(x, _AXIAL),
  # Gravity in the base frame.
  "projected_gravity": lambda x: _sign(x, _POLAR),
  # Joint position/velocity relative to the default pose, and the last raw
  # action (20 joint position targets, no other action term).
  "joint_pos": mirror_joints,
  "joint_vel": mirror_joints,
  "actions": mirror_joints,
  # IMU velocimeter in the base frame.
  "base_lin_vel": lambda x: _sign(x, _POLAR),
  # AMP key bodies, position and orientation in the torso frame.
  "body_pos_b": lambda x: _mirror_bodies(x, _POLAR),
  "body_ori_b": lambda x: _mirror_bodies(x, _ROT_2COL),
  # Ball position and velocity in the torso frame.
  "ball_pos_b": lambda x: _sign(x, _POLAR),
  "ball_lin_vel_b": lambda x: _sign(x, _POLAR),
  # One-hot [kicking, post_kick]: no side.
  "kick_state": _identity,
  # Target kick direction (x, y) in the base yaw frame.
  "kick_dir_b": lambda x: _sign(x, (1.0, -1.0)),
  # Kick intensity command in [0, 1]: no side.
  "kick_intensity": _identity,
}


def _mirror_group(
  obs: torch.Tensor, terms: tuple[tuple[str, int], ...], history: int
) -> torch.Tensor:
  frame_dim = sum(d for _, d in terms)
  if obs.shape[-1] != history * frame_dim:
    raise ValueError(
      f"Kick observation dim mismatch: got {obs.shape[-1]}, expected "
      f"{history} x {frame_dim} = {history * frame_dim}."
    )
  n = obs.shape[0]
  # Time-major history: [frame_0 terms, frame_1 terms, ...].
  frames = obs.reshape(n * history, frame_dim)
  out = torch.empty_like(frames)
  start = 0
  for name, dim in terms:
    out[:, start : start + dim] = _TERM_MIRROR[name](frames[:, start : start + dim])
    start += dim
  return out.reshape(n, history * frame_dim)


def _mirror_group_term_major(
  obs: torch.Tensor, layout: tuple[tuple[str, int, int], ...]
) -> torch.Tensor:
  """Mirror a term-major observation with a history length per term."""
  total = sum(dim * hist for _, dim, hist in layout)
  if obs.shape[-1] != total:
    raise ValueError(
      f"Kick observation dim mismatch: got {obs.shape[-1]}, expected {total} "
      f"(term-major layout {layout})."
    )
  n = obs.shape[0]
  out = torch.empty_like(obs)
  start = 0
  for name, dim, hist in layout:
    stop = start + dim * hist
    steps = obs[:, start:stop].reshape(n * hist, dim)
    out[:, start:stop] = _TERM_MIRROR[name](steps).reshape(n, dim * hist)
    start = stop
  return out


def mirror_kick_actor_obs(obs: torch.Tensor) -> torch.Tensor:
  return _mirror_group_term_major(obs, KICK_ACTOR_LAYOUT)


def mirror_kick_critic_obs(obs: torch.Tensor) -> torch.Tensor:
  return _mirror_group(obs, KICK_CRITIC_TERMS, CRITIC_HISTORY_STEPS)


def mirror_kick_actions(actions: torch.Tensor) -> torch.Tensor:
  if actions.shape[-1] != JOINT_DIM:
    raise ValueError(
      f"Kick action dim mismatch: got {actions.shape[-1]}, expected {JOINT_DIM}."
    )
  return mirror_joints(actions)


_layout_checked = False


def _check_kick_obs_layout(env) -> None:
  """Compare the env observation and action layout with the constants above.

  The check runs one time. It does nothing if ``env`` is None (unit tests).
  """
  global _layout_checked
  if _layout_checked or env is None:
    return
  unwrapped = getattr(env, "unwrapped", env)
  om = unwrapped.observation_manager
  am = unwrapped.action_manager
  for group, expected, ordering in (
    # A flat term history has the term dim (hist * dim,) in mjlab.
    ("actor", [(name, (hist * dim,)) for name, dim, hist in KICK_ACTOR_LAYOUT], "term"),
    ("critic", [(name, (CRITIC_HISTORY_STEPS, dim)) for name, dim in KICK_CRITIC_TERMS], "time"),
  ):
    got = [
      (name, tuple(int(d) for d in dims))
      for name, dims in zip(om.active_terms[group], om.group_obs_term_dim[group])
    ]
    if got != expected:
      raise ValueError(
        f"Pi Plus kick '{group}' observation layout mismatch: got {got}, "
        f"expected {expected}."
      )
    group_cfg = om.cfg[group]
    if ordering == "time":
      # A group history makes mjlab interleave the terms by time step.
      if group_cfg.history_ordering != "time" or group_cfg.history_length is None:
        raise ValueError(
          f"Pi Plus kick '{group}' needs a group history with ordering 'time', got "
          f"history_length={group_cfg.history_length}, ordering '{group_cfg.history_ordering}'."
        )
    else:
      # No group history: each term flattens its own history (term-major).
      flat = all(t.flatten_history_dim for t in om._group_obs_term_cfgs[group])
      if group_cfg.history_length is not None or not flat:
        raise ValueError(
          f"Pi Plus kick '{group}' needs a term-major layout (no group history, "
          f"flatten_history_dim=True on each term), got history_length="
          f"{group_cfg.history_length}, all terms flat: {flat}."
        )
    # The body mirror needs the AMP body order.
    for term_name, term_cfg in zip(om.active_terms[group], om._group_obs_term_cfgs[group]):
      body_cfg = term_cfg.params.get("body_cfg")
      if body_cfg is not None and (
        tuple(body_cfg.body_names) != tuple(AMP_BODY_NAMES) or not body_cfg.preserve_order
      ):
        raise ValueError(
          f"Pi Plus kick '{group}/{term_name}' body order mismatch: got "
          f"{body_cfg.body_names} (preserve_order={body_cfg.preserve_order}), "
          f"expected {AMP_BODY_NAMES} in this order."
        )
  if list(am.active_terms) != ["joint_pos"]:
    raise ValueError(
      f"Pi Plus kick action terms must be ['joint_pos'], got {list(am.active_terms)}."
    )
  joint_names = tuple(am.get_term("joint_pos").target_names)
  if joint_names != PIPLUS_JOINT_NAMES:
    raise ValueError(
      f"Pi Plus kick action joint order mismatch: got {joint_names}, "
      f"expected {PIPLUS_JOINT_NAMES}."
    )
  robot_joints = tuple(unwrapped.scene["robot"].joint_names)
  if robot_joints != PIPLUS_JOINT_NAMES:
    raise ValueError(
      f"Pi Plus kick robot joint order mismatch: got {robot_joints}, "
      f"expected {PIPLUS_JOINT_NAMES}."
    )
  _layout_checked = True


def augment_symmetries_piplus_kick(
  env=None,
  obs: torch.Tensor | None = None,
  actions: torch.Tensor | None = None,
  obs_type: str = "policy",
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
  """Apply the left/right mirror to a PPO mini-batch.

  The output has the original samples first and the mirrored samples second.
  ``obs_type`` "policy" selects the actor layout, "critic" the critic layout.
  """
  _check_kick_obs_layout(env)
  if obs is not None:
    if obs_type == "policy":
      mirrored = mirror_kick_actor_obs(obs)
    elif obs_type == "critic":
      mirrored = mirror_kick_critic_obs(obs)
    else:
      raise ValueError(f"Unsupported obs_type '{obs_type}'.")
    obs = torch.cat((obs, mirrored), dim=0)
  if actions is not None:
    actions = torch.cat((actions, mirror_kick_actions(actions)), dim=0)
  return obs, actions
