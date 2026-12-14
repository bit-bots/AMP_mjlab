from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import BuiltinSensor, ContactSensor
from mjlab.utils.lab_api.math import (
  quat_apply_inverse,
  yaw_quat,
  quat_apply,
  subtract_frame_transforms,
)
from mjlab.utils.lab_api.string import (
  resolve_matching_names_values,
)

from src.assets.objects import BALL_RADIUS

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def _get_delay_env_mask(env: ManagerBasedRlEnv) -> torch.Tensor | None:
  """Get delaying env mask from DelayedTerminationManager if installed."""
  tm = env.termination_manager
  delay_env_mask = getattr(tm, "_delay_env_mask", None)
  delay_counters = getattr(tm, "_delay_counters", None)
  if isinstance(delay_env_mask, torch.Tensor) and isinstance(delay_counters, torch.Tensor):
    return delay_env_mask & (delay_counters > 0)
  return None


def _apply_delay_env_reward_scaling(
  env: ManagerBasedRlEnv,
  reward: torch.Tensor,
  mask_delay: bool,
  delay_env_rew_ratio: float,
) -> torch.Tensor:
  if not mask_delay:
    return reward

  delay_env_mask = _get_delay_env_mask(env)
  if delay_env_mask is None:
    return reward

  scaled_reward = reward * delay_env_rew_ratio
  return torch.where(delay_env_mask, scaled_reward, reward)


def _apply_delay_env_reward_mask_only(
  env: ManagerBasedRlEnv,
  reward: torch.Tensor,
  mask_delay: bool,
  delay_env_rew_ratio: float,
) -> torch.Tensor:
  if not mask_delay:
    return torch.zeros_like(reward)

  delay_env_mask = _get_delay_env_mask(env)
  if delay_env_mask is None:
    return torch.zeros_like(reward)

  scaled_reward = reward * delay_env_rew_ratio
  masked_reward = torch.where(delay_env_mask, scaled_reward, torch.zeros_like(reward))
  return masked_reward

def track_anchor_linear_velocity(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  mask_delay: bool = False,
  delay_env_rew_ratio: float = 1.0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  anchor_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=()),
) -> torch.Tensor:
  """Reward for tracking the commanded anchor linear velocity.

  The commanded z velocity is assumed to be zero.
  """
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."

  command_xyz_b = torch.cat((command[:, :2], torch.zeros_like(command[:, :1])), dim=-1)
  command_xyz_w = quat_apply(
    yaw_quat(asset.data.body_link_quat_w[:, anchor_cfg.body_ids[0]]),
    command_xyz_b,
  )
  lin_vel_error = torch.sum(torch.square(command_xyz_w[:,:3] - asset.data.body_link_lin_vel_w[:, anchor_cfg.body_ids[0], :3]), dim=1)
  reward = torch.exp(-lin_vel_error / std**2)
  return _apply_delay_env_reward_scaling(env, reward, mask_delay, delay_env_rew_ratio)


def track_anchor_angular_velocity(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  mask_delay: bool = False,
  delay_env_rew_ratio: float = 1.0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  anchor_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=()),
) -> torch.Tensor:
  """Reward heading error for heading-controlled envs, angular velocity for others.

  The commanded xy angular velocities are assumed to be zero.
  """
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."

  anchor_ang_vel_w = asset.data.body_link_ang_vel_w[:, anchor_cfg.body_ids[0]]
  anchor_ang_z_vel_w = anchor_ang_vel_w[:, 2]
  command_ang_vel_w = command[:, 2]
  ang_vel_z_error = torch.square(command_ang_vel_w - anchor_ang_z_vel_w)

  anchor_ang_vel_b =  quat_apply_inverse(
    asset.data.body_link_quat_w[:, anchor_cfg.body_ids[0]],
    anchor_ang_vel_w,
  )
  ang_vel_xy_error = torch.sum(torch.square(anchor_ang_vel_b[:, :2]), dim=-1)

  total_error = ang_vel_z_error + ang_vel_xy_error

  reward = torch.exp(-total_error / std**2)
  return _apply_delay_env_reward_scaling(env, reward, mask_delay, delay_env_rew_ratio)

def body_ang_vel_xy_l2(
  env: ManagerBasedRlEnv,
  std: float,
  mask_delay: bool = False,
  delay_env_rew_ratio: float = 1.0,
  body_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=()),
) -> torch.Tensor:
  """Reward heading error for heading-controlled envs, angular velocity for others.

  The commanded xy angular velocities are assumed to be zero.
  """
  asset: Entity = env.scene[body_cfg.name]
  body_ang_vel_w = asset.data.body_link_ang_vel_w[:, body_cfg.body_ids[0]]
  body_ang_vel_b = quat_apply_inverse(
    asset.data.body_link_quat_w[:, body_cfg.body_ids[0]],
    body_ang_vel_w,
  )
  body_ang_vel_xy_b = body_ang_vel_b[:, :2]
  ang_vel_xy_error = torch.sum(torch.square(body_ang_vel_xy_b), dim=-1)

  reward = torch.exp(-ang_vel_xy_error / std**2)
  return _apply_delay_env_reward_scaling(env, reward, mask_delay, delay_env_rew_ratio)

def track_root_height(
  env: ManagerBasedRlEnv,
  std: float,
  mask_delay: bool = False,
  delay_env_rew_ratio: float = 1.0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward for tracking the commanded anchor height."""
  asset: Entity = env.scene[asset_cfg.name]

  desired_height = asset.data.default_root_state[:, 2]
  cur_root_height = asset.data.body_link_pos_w[:, 0, 2]
  height_error = torch.square(desired_height - cur_root_height)
  reward = torch.exp(-height_error / std**2)
  return _apply_delay_env_reward_mask_only(env, reward, mask_delay, delay_env_rew_ratio)

def feet_slip(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  command_name: str,
  command_threshold: float = 0.01,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize foot sliding (xy velocity while in contact)."""
  asset: Entity = env.scene[asset_cfg.name]
  contact_sensor: ContactSensor = env.scene[sensor_name]
  command = env.command_manager.get_command(command_name)
  assert command is not None
  linear_norm = torch.norm(command[:, :2], dim=1)
  angular_norm = torch.abs(command[:, 2])
  total_command = linear_norm + angular_norm
  active = (total_command > command_threshold).float()
  assert contact_sensor.data.found is not None
  in_contact = (contact_sensor.data.found > 0).float()  # [B, N]
  foot_vel_xy = asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2]  # [B, N, 2]
  vel_xy_norm = torch.norm(foot_vel_xy, dim=-1)  # [B, N]
  vel_xy_norm_sq = torch.square(vel_xy_norm)  # [B, N]
  cost = torch.sum(vel_xy_norm_sq * in_contact, dim=1) * active
  num_in_contact = torch.sum(in_contact)
  mean_slip_vel = torch.sum(vel_xy_norm * in_contact) / torch.clamp(
    num_in_contact, min=1
  )
  env.extras["log"]["Metrics/slip_velocity_mean"] = mean_slip_vel
  return cost

def soft_landing(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  command_name: str | None = None,
  command_threshold: float = 0.05,
) -> torch.Tensor:
  """Penalize high impact forces at landing to encourage soft footfalls."""
  contact_sensor: ContactSensor = env.scene[sensor_name]
  sensor_data = contact_sensor.data
  assert sensor_data.force is not None
  forces = sensor_data.force  # [B, N, 3]
  force_magnitude = torch.norm(forces, dim=-1)  # [B, N]
  first_contact = contact_sensor.compute_first_contact(dt=env.step_dt)  # [B, N]
  landing_impact = force_magnitude * first_contact.float()  # [B, N]
  cost = torch.sum(landing_impact, dim=1)  # [B]
  num_landings = torch.sum(first_contact.float())
  mean_landing_force = torch.sum(landing_impact) / torch.clamp(num_landings, min=1)
  env.extras["log"]["Metrics/landing_force_mean"] = mean_landing_force
  if command_name is not None:
    command = env.command_manager.get_command(command_name)
    if command is not None:
      linear_norm = torch.norm(command[:, :2], dim=1)
      angular_norm = torch.abs(command[:, 2])
      total_command = linear_norm + angular_norm
      active = (total_command > command_threshold).float()
      cost = cost * active
  return cost

def _offset_anchor_pos_w(
  robot: Entity,
  anchor_cfg: SceneEntityCfg,
  offset_b: tuple[float, float, float] | torch.Tensor,
) -> torch.Tensor:
  """Anchor body position, shifted by a local-frame offset (e.g. off-center
  toward the kicking foot instead of the body origin). ``offset_b`` is either
  a static (x, y, z) tuple shared by all envs, or a per-env ``(N, 3)`` tensor
  (e.g. from ``_adaptive_foot_offset_b``)."""
  pos_w = robot.data.body_link_pos_w[:, anchor_cfg.body_ids[0]]
  quat_w = robot.data.body_link_quat_w[:, anchor_cfg.body_ids[0]]
  if isinstance(offset_b, torch.Tensor):
    offset = offset_b
  else:
    if offset_b == (0.0, 0.0, 0.0):
      return pos_w
    offset = torch.tensor(offset_b, device=pos_w.device, dtype=pos_w.dtype).expand(
      pos_w.shape[0], 3
    )
  return pos_w + quat_apply(quat_w, offset)


def local_kick_dir_xy(env: ManagerBasedRlEnv, robot: Entity) -> torch.Tensor:
  """Target kick direction (``env.kick_dir_world``) in the robot's local yaw
  frame -- x forward, y left. Duplicates ``kick_dir_heading_b``'s math
  (mdp/observations.py) rather than importing it, to avoid a rewards<->
  observations import cycle; keep the two in sync if either changes."""
  kick_dir = getattr(env, "kick_dir_world", None)
  if kick_dir is None:
    n = robot.data.root_link_pos_w.shape[0]
    return torch.zeros(n, 2, device=robot.data.root_link_pos_w.device)
  kick_dir = kick_dir / (torch.norm(kick_dir, dim=-1, keepdim=True) + 1e-6)
  yaw = robot.data.heading_w
  cos_yaw, sin_yaw = torch.cos(yaw), torch.sin(yaw)
  x_b = cos_yaw * kick_dir[:, 0] + sin_yaw * kick_dir[:, 1]
  y_b = -sin_yaw * kick_dir[:, 0] + cos_yaw * kick_dir[:, 1]
  return torch.stack([x_b, y_b], dim=-1)


def select_kick_foot_is_left(
  ball_pos_b_xy: torch.Tensor,
  kick_dir_b_xy: torch.Tensor,
  angle_threshold_deg: float = 20.0,
) -> torch.Tensor:
  """Hard decision for which foot SHOULD strike the ball, given the ball's
  current position and the target kick angle, both in the robot's local
  (base-heading) frame -- x forward, y left, matching ``local_kick_dir_xy``/
  ``kick_dir_heading_b``'s convention.

  Within ``angle_threshold_deg`` of straight ahead, go by which side the
  ball is actually on (a roughly-forward kick uses whichever foot is
  nearer). Beyond that, go by the angle alone: a kick angled left needs the
  RIGHT foot to swing across the body, one angled right needs the LEFT foot
  -- regardless of which side the ball is on. No blending between the two
  regimes -- interactively tuned and validated as a hard rule, see the kick
  foot selector debug tool.
  """
  angle = torch.atan2(kick_dir_b_xy[:, 1], kick_dir_b_xy[:, 0])
  threshold = math.radians(angle_threshold_deg)
  in_band = torch.abs(angle) <= threshold
  by_position = ball_pos_b_xy[:, 1] >= 0.0
  by_angle = angle < 0.0
  return torch.where(in_band, by_position, by_angle)


def _adaptive_foot_offset_b(
  env: ManagerBasedRlEnv,
  robot: Entity,
  anchor_cfg: SceneEntityCfg,
  obj_pos_w: torch.Tensor,
  magnitude: float,
  angle_threshold_deg: float = 20.0,
) -> torch.Tensor:
  """Per-env local-frame (x, y, z) offset toward whichever foot the current
  ``select_kick_foot_is_left`` decision picks: local -Y (the robot's right,
  see ``foot_medial_alignment``'s convention) for a right-foot selection,
  local +Y (the left) for a left-foot selection -- re-evaluated every step
  from the CURRENT ball position and target kick angle, so the approach
  target always tracks the foot the robot is actually meant to kick with,
  instead of just the ball's raw side."""
  anchor_pos_w = robot.data.body_link_pos_w[:, anchor_cfg.body_ids[0]]
  anchor_quat_w = robot.data.body_link_quat_w[:, anchor_cfg.body_ids[0]]
  obj_pos_b, _ = subtract_frame_transforms(anchor_pos_w, anchor_quat_w, obj_pos_w)
  kick_dir_b = local_kick_dir_xy(env, robot)
  is_left = select_kick_foot_is_left(obj_pos_b[:, :2], kick_dir_b, angle_threshold_deg)
  side_sign = torch.where(
    is_left,
    torch.ones_like(obj_pos_b[:, 1]),
    -torch.ones_like(obj_pos_b[:, 1]),
  )
  offset_y = side_sign * magnitude
  zeros = torch.zeros_like(offset_y)
  return torch.stack([zeros, offset_y, zeros], dim=-1)


def move_toward_object(
  env: ManagerBasedRlEnv,
  object_cfg: SceneEntityCfg,
  anchor_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=()),
  offset_b: tuple[float, float, float] = (0.0, 0.0, 0.0),
  alignment_power: float = 1.0,
  adaptive_foot_offset: float | None = None,
  foot_select_angle_threshold_deg: float = 20.0,
) -> torch.Tensor:
  """World-frame, heading-independent reward for the anchor's speed toward a
  free-body object.

  reward = ``speed * sign(cos(angle)) * |cos(angle)| ** alignment_power``,
  where ``angle`` is between the anchor's own linear velocity and the unit
  direction from the (locally-offset) anchor position to the object.
  ``alignment_power`` > 1 narrows the reward around the correct heading: a
  bare cosine (power=1) gives most of its max credit even fairly off-angle
  (e.g. cos(30deg)=0.87), while cubing it (power=3) drops that same
  30deg-off motion to ~0.65 and 60deg-off to ~0.13, so only genuinely
  well-aimed motion is rewarded much. Moving AWAY from the object
  (angle > 90deg) is penalized, not just zero -- the sign is preserved
  through the power regardless of whether ``alignment_power`` is odd or
  even. No distance scaling (would vanish right at the object -- see git
  history) and no upper cap on speed.

  Deliberately uses the anchor body's own linear velocity, not the offset
  point's true (``omega x r``-corrected) velocity: pure rotation in place
  (zero body translation) then scores zero regardless of how far the local
  offset sweeps through space, so pivoting/circling without actually
  translating the body isn't rewarded (confirmed empirically: circling
  scored a high reward when the offset-corrected velocity was used instead).

  ``offset_b``: local-frame offset from the anchor body's origin (e.g. toward
  the kicking foot rather than the torso center), used for the tracked
  position only. Ignored if ``adaptive_foot_offset`` is set.

  ``adaptive_foot_offset``: if set, overrides ``offset_b`` with a per-env
  offset of this magnitude toward whichever foot ``select_kick_foot_is_left``
  currently picks (see ``_adaptive_foot_offset_b``), so the approach target
  follows the selected foot instead of always favoring one.
  """
  robot: Entity = env.scene[anchor_cfg.name]
  obj: Entity = env.scene[object_cfg.name]

  offset = (
    _adaptive_foot_offset_b(
      env, robot, anchor_cfg, obj.data.root_link_pos_w, adaptive_foot_offset,
      foot_select_angle_threshold_deg,
    )
    if adaptive_foot_offset is not None
    else offset_b
  )
  anchor_pos = _offset_anchor_pos_w(robot, anchor_cfg, offset)[:, :2]
  anchor_vel = robot.data.body_link_lin_vel_w[:, anchor_cfg.body_ids[0], :2]
  to_obj = obj.data.root_link_pos_w[:, :2] - anchor_pos
  direction = to_obj / (torch.norm(to_obj, dim=-1, keepdim=True) + 1e-6)
  speed = torch.norm(anchor_vel, dim=-1)
  cos_align = torch.clamp(torch.sum(anchor_vel * direction, dim=-1) / (speed + 1e-6), -1.0, 1.0)
  signed_align = torch.sign(cos_align) * torch.abs(cos_align) ** alignment_power
  return speed * signed_align


def _smoothstep(a: float, b: float, x: torch.Tensor) -> torch.Tensor:
  t = torch.clamp((x - a) / (b - a), 0.0, 1.0)
  return t * t * (3.0 - 2.0 * t)


def approach_field(
  p: torch.Tensor,
  slot_back: float,
  slot_lateral: float,
  keepout_radius: float,
  softness: float,
  circle_fade: float,
  lane_half_width: float,
  lane_strength: float,
  lane_behind_gain: float,
  max_speed: float,
  keepout_push: float = 1.5,
  swirl: float = 1.0,
  swirl_width: float = 0.25,
) -> torch.Tensor:
  """Base velocity field for the approach to the ball, in the ball frame.

  ``p``: (N, 2) base position, ball at the origin, kick direction = +x, +y to
  its left. Returns the velocity ``(N, 2)`` in the same frame.

  The field has two mirrored slots at ``(-slot_back, +/-slot_lateral)``. A
  robot goes to the slot on its own side of the kick line. The field is the
  sum of three terms, normalised, with the speed set by the distance to the
  slot:

  1. Attraction: a unit vector toward the own-side slot.
  2. Keep-out circle around the ball (radius ``max(keepout_radius, |slot|)``,
     so the slot may lie inside it): a push-out that grows inside the circle
     over ``softness``, and a swirl around the ball toward the slot angle. Both
     fade out over ``circle_fade`` rad before the slot angle and are off behind
     it, so the robot can go in to the slot.
  3. Keep-out line along the kick direction: a sideways push to the own side
     inside a lane of half-width ``lane_half_width``, reduced by
     ``lane_behind_gain`` behind the ball.

  Same maths as the "Ball Approach Field" web viewer.
  """
  x = p[:, 0]
  y = p[:, 1]
  sg = torch.where(y >= 0.0, 1.0, -1.0)
  ya = y.abs()
  slot_r = math.hypot(slot_back, slot_lateral)
  ring = max(keepout_radius, slot_r)
  r = torch.clamp(torch.hypot(x, ya), min=1e-6)
  ux, uy = x / r, ya / r
  th = torch.atan2(ya, x)
  thg = math.atan2(slot_lateral, -slot_back)

  # 1. Attraction to the own-side slot.
  gx_, gy_ = -slot_back, slot_lateral
  dg = torch.hypot(gx_ - x, gy_ - ya)
  ax = (gx_ - x) / torch.clamp(dg, min=1e-6)
  ay = (gy_ - ya) / torch.clamp(dg, min=1e-6)

  # 2. Keep-out circle: push-out and swirl.
  act = 1.0 - _smoothstep(thg - circle_fade, thg, th)
  rho = keepout_push * _smoothstep(ring + softness, ring, r) * act
  swirl_dir = torch.tanh(4.0 * (torch.remainder(thg - th + math.pi, 2.0 * math.pi) - math.pi))
  bump = torch.exp(-(((r - ring) / swirl_width) ** 2)) * act
  cx = ux * rho + (-uy) * swirl_dir * swirl * bump
  cy = uy * rho + ux * swirl_dir * swirl * bump

  # 3. Keep-out line.
  behind_gain = lane_behind_gain + (1.0 - lane_behind_gain) * _smoothstep(-0.3, 0.1, x)
  line_y = lane_strength * behind_gain * torch.exp(-((ya / lane_half_width) ** 2)) * torch.tanh(ya / 0.08)

  vx = ax + cx
  vy = ay + cy + line_y
  n = torch.clamp(torch.hypot(vx, vy), min=1e-6)
  c1 = min(0.30, 0.6 * slot_r)
  speed = max_speed * torch.clamp(dg / c1, max=1.0)
  return torch.stack([vx / n * speed, sg * vy / n * speed], dim=-1)


def move_along_approach_field(
  env: ManagerBasedRlEnv,
  object_cfg: SceneEntityCfg,
  anchor_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=()),
  slot_back: float = 0.05,
  slot_lateral: float = 0.12,
  keepout_radius: float = 0.30,
  softness: float = 0.15,
  circle_fade: float = 0.6,
  lane_half_width: float = 0.40,
  lane_strength: float = 1.0,
  lane_behind_gain: float = 0.35,
  max_speed: float = 1.0,
  keepout_push: float = 1.5,
  swirl: float = 1.0,
  swirl_width: float = 0.25,
) -> torch.Tensor:
  """Reward the anchor's velocity along the approach field (see
  ``approach_field``).

  The field lives in the ball frame with the target kick direction
  (``env.kick_dir_world``) as +x, taken at the anchor's position. reward =
  ``min(v . u, |field speed|)`` with ``u`` the unit field direction: speed
  along the field is paid up to the field's own speed (which falls to zero at
  the slot), and motion against the field is penalized linearly. Uses the
  anchor's linear velocity, so turning in place earns nothing.
  """
  robot: Entity = env.scene[anchor_cfg.name]
  ball: Entity = env.scene[object_cfg.name]
  kick_dir = getattr(env, "kick_dir_world", None)
  if kick_dir is None:
    return torch.zeros(env.num_envs, device=env.device)
  kick_dir = kick_dir / (torch.norm(kick_dir, dim=-1, keepdim=True) + 1e-6)
  rel = robot.data.body_link_pos_w[:, anchor_cfg.body_ids[0], :2] - ball.data.root_link_pos_w[:, :2]
  # World to ball frame: x along the kick direction, y = 90 deg to its left.
  px = rel[:, 0] * kick_dir[:, 0] + rel[:, 1] * kick_dir[:, 1]
  py = -rel[:, 0] * kick_dir[:, 1] + rel[:, 1] * kick_dir[:, 0]
  v_field = approach_field(
    torch.stack([px, py], dim=-1),
    slot_back, slot_lateral, keepout_radius, softness, circle_fade,
    lane_half_width, lane_strength, lane_behind_gain, max_speed,
    keepout_push, swirl, swirl_width,
  )
  field_speed = torch.norm(v_field, dim=-1)
  u = v_field / torch.clamp(field_speed, min=1e-6).unsqueeze(-1)
  # Robot velocity into the ball frame.
  vel = robot.data.body_link_lin_vel_w[:, anchor_cfg.body_ids[0], :2]
  vx = vel[:, 0] * kick_dir[:, 0] + vel[:, 1] * kick_dir[:, 1]
  vy = -vel[:, 0] * kick_dir[:, 1] + vel[:, 1] * kick_dir[:, 0]
  along = vx * u[:, 0] + vy * u[:, 1]
  return torch.minimum(along, field_speed)


def torso_orient_to_object(
  env: ManagerBasedRlEnv,
  object_cfg: SceneEntityCfg,
  anchor_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=()),
  offset_b: tuple[float, float, float] = (0.0, 0.0, 0.0),
  adaptive_foot_offset: float | None = None,
  foot_select_angle_threshold_deg: float = 20.0,
) -> torch.Tensor:
  """Reward the anchor body's forward direction pointing at a free-body object.

  reward = exp(-|angle to object in the anchor's local frame|), 1.0 when the
  object is dead ahead, decaying smoothly as it swings to the side/behind.
  Mirrors mjxperiment kick.py's ``_reward_orient_to_ball``.

  ``offset_b``: see ``move_toward_object`` -- shifts which point's-eye-view the
  angle is computed from, without changing the anchor's own orientation axes.
  Ignored if ``adaptive_foot_offset`` is set; see ``move_toward_object`` for
  what that does.
  """
  robot: Entity = env.scene[anchor_cfg.name]
  obj: Entity = env.scene[object_cfg.name]

  offset = (
    _adaptive_foot_offset_b(
      env, robot, anchor_cfg, obj.data.root_link_pos_w, adaptive_foot_offset,
      foot_select_angle_threshold_deg,
    )
    if adaptive_foot_offset is not None
    else offset_b
  )
  anchor_pos_w = _offset_anchor_pos_w(robot, anchor_cfg, offset)
  anchor_quat_w = robot.data.body_link_quat_w[:, anchor_cfg.body_ids[0]]
  pos_b, _ = subtract_frame_transforms(
    anchor_pos_w, anchor_quat_w, obj.data.root_link_pos_w, obj.data.root_link_quat_w
  )
  angle = torch.atan2(pos_b[:, 1], pos_b[:, 0])
  return torch.exp(-torch.abs(angle))


def foot_slip_penalty(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize foot sliding (xy velocity while in ground contact).

  Unconditional version of ``mdp.feet_slip`` (mjlab.tasks.velocity): that one
  gates the penalty on a velocity command's magnitude, but the kick task has no
  velocity command, so this just penalizes slip whenever a tracked foot site is
  in contact, regardless of intent.
  """
  asset: Entity = env.scene[asset_cfg.name]
  contact_sensor: ContactSensor = env.scene[sensor_name]
  assert contact_sensor.data.found is not None
  in_contact = (contact_sensor.data.found > 0).float()
  foot_vel_xy = asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2]
  vel_xy_norm_sq = torch.sum(torch.square(foot_vel_xy), dim=-1)
  return torch.sum(vel_xy_norm_sq * in_contact, dim=1)


def foot_base_proximity_penalty(
  env: ManagerBasedRlEnv,
  foot_cfg: SceneEntityCfg,
  base_cfg: SceneEntityCfg,
  min_dist: float = 0.4,
) -> torch.Tensor:
  """Penalize a foot getting closer than ``min_dist`` to the base_link body
  (straight-line 3D distance) -- discourages unnatural tucked-leg poses or
  a foot swinging in close to the torso/base instead of out toward the
  ball. 0 when at or beyond ``min_dist``, growing linearly as it gets
  closer, so the gradient still points away from the base even well
  inside the violation zone.
  """
  robot: Entity = env.scene[foot_cfg.name]
  foot_pos = robot.data.body_link_pos_w[:, foot_cfg.body_ids[0]]
  base_pos = robot.data.body_link_pos_w[:, base_cfg.body_ids[0]]
  dist = torch.norm(foot_pos - base_pos, dim=-1)
  return torch.clamp(min_dist - dist, min=0.0)


def ball_under_base_penalty(
  env: ManagerBasedRlEnv,
  ball_cfg: SceneEntityCfg,
  base_cfg: SceneEntityCfg,
  radius: float = 0.05,
) -> torch.Tensor:
  """1 while the ball center is within ``radius`` (horizontal distance) of the
  base_link projected onto the ground, else 0 -- the ball is then under the
  robot, between the legs, where a kick is not possible."""
  ball: Entity = env.scene[ball_cfg.name]
  robot: Entity = env.scene[base_cfg.name]
  ball_xy = ball.data.root_link_pos_w[:, :2]
  base_xy = robot.data.body_link_pos_w[:, base_cfg.body_ids[0], :2]
  return (torch.norm(ball_xy - base_xy, dim=-1) < radius).float()


def object_contact_reward(
  env: ManagerBasedRlEnv,
  sensor_name: str,
) -> torch.Tensor:
  """Binary reward while the named contact sensor registers a contact."""
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  return (sensor.data.found > 0).any(dim=-1).float()


def first_object_contact_reward(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  state_attr: str = "contact_reward_claimed",
  ready_attr: str | None = None,
) -> torch.Tensor:
  """One-shot reward on the first step the sensor registers contact, not again
  until the tracked object (ball) is repositioned.

  ``object_contact_reward`` pays out every step contact holds, which let the
  kick-task policy farm reward by just resting the right foot on the ball
  instead of kicking it. This claims the reward once per object "life": the
  claim flag (``state_attr`` on ``env``) is cleared by ``_place_ball_near_robot``
  (mdp/events.py) whenever the ball's position is reset -- either the episode
  reset or the post-kick ``kick_contact_cycle`` respawn -- so a fresh touch
  after the next reset earns the reward again.

  ``ready_attr`` is an optional extra gate: if set to an attribute name that
  exists on ``env`` and is truthy for a given env, contact only counts while
  that flag is set. Unused by the kick task (no such gating attribute is
  set there anymore); kept for other tasks that might want it.
  """
  claimed = getattr(env, state_attr, None)
  if claimed is None:
    claimed = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  touching = (sensor.data.found > 0).any(dim=-1)
  if ready_attr is not None:
    ready = getattr(env, ready_attr, None)
    if ready is not None:
      touching = touching & ready
  new_touch = touching & ~claimed
  setattr(env, state_attr, claimed | touching)
  return new_touch.float()


def ball_kick_contact_reward(
  env: ManagerBasedRlEnv,
  wrong_foot_penalty: float = 0.5,
) -> torch.Tensor:
  """One-shot reward the step a kick is detected, foot-gated: full reward
  (+1) if the foot that actually struck the ball was the one
  ``select_kick_foot_is_left`` says should have been used, a penalty
  (``-wrong_foot_penalty``) if the other foot struck it instead. Not paid
  again until the ball is repositioned.

  Sourced entirely from ``kick_contact_cycle`` (mdp/events.py), which is the
  single authority on "did a kick just happen" (a ball-speed spike AND a
  genuine foot/ball contact-sensor touch, via ``contact_sensor_touched`` --
  speed alone false-triggers from gravity/terrain motion on non-flat
  ground, and contact alone would let the policy "rest" a foot on the ball,
  so both are required) and "which foot actually did it" (whichever
  configured foot was closest to the ball at that moment).
  ``env.kick_new_contact`` is a transient this-event-round flag (overwritten
  every step, not held) and
  ``env.kick_foot_correct`` is frozen for the whole post-kick window --
  this function only reads them, it holds no state of its own.
  """
  new_contact = getattr(env, "kick_new_contact", None)
  if new_contact is None:
    return torch.zeros(env.num_envs, device=env.device)
  foot_correct = getattr(env, "kick_foot_correct", None)
  if foot_correct is None:
    foot_correct = torch.ones_like(new_contact)
  reward = torch.where(
    foot_correct,
    torch.ones_like(new_contact, dtype=torch.float32),
    torch.full_like(new_contact, -wrong_foot_penalty, dtype=torch.float32),
  )
  return torch.where(new_contact, reward, torch.zeros_like(reward))


def contact_sensor_touched(sensor: ContactSensor, force_threshold: float = 0.1) -> torch.Tensor:
  """Whether a contact registered at ANY substep within the current control
  step, not just the final one ``found`` samples -- a fast strike-and-
  separate can happen entirely within one step's decimation loop and be
  invisible to ``found`` alone (confirmed empirically: ball visibly moves,
  ``found`` never shows touching that step).

  Uses ``force_history`` (populated when the sensor's ``fields`` includes
  "force" and ``history_length`` is set to at least the sim's decimation --
  see ``ContactSensorCfg``'s docstring) if available, falling back to plain
  ``found`` otherwise.
  """
  data = sensor.data
  if data.force_history is not None:
    force_mag = torch.norm(data.force_history, dim=-1)  # [B, N, H]
    return (force_mag > force_threshold).any(dim=(1, 2))
  assert data.found is not None
  return (data.found > 0).any(dim=-1)


def cross_foot_touch_penalty(
  env: ManagerBasedRlEnv,
  right_sensor_name: str,
  left_sensor_name: str,
  state_attr: str = "ball_first_touch_foot",
) -> torch.Tensor:
  """Penalize a foot touching the ball after the OTHER foot already touched
  it first, for the same ball "life" -- encourages a single clean strike
  with one foot rather than both feet fumbling/scrambling at the ball.

  ``state_attr`` (int8 on ``env``: -1 = no foot has touched yet this life,
  0 = right touched first, 1 = left touched first) is cleared by
  ``_place_ball_near_robot`` (mdp/events.py) whenever the ball is
  repositioned (episode reset or post-kick respawn), so a fresh ball life
  starts unclaimed again.

  If both feet are already touching on the very step the first touch is
  recorded, "which one was first" is ambiguous, so neither is blamed that
  step -- the penalty only targets the OTHER foot showing up after a first
  toucher has already been established.
  """
  right: ContactSensor = env.scene[right_sensor_name]
  left: ContactSensor = env.scene[left_sensor_name]
  right_touch = contact_sensor_touched(right)
  left_touch = contact_sensor_touched(left)

  first_foot = getattr(env, state_attr, None)
  if first_foot is None:
    first_foot = torch.full((env.num_envs,), -1, dtype=torch.int8, device=env.device)

  unclaimed = first_foot == -1
  only_right = right_touch & ~left_touch
  only_left = left_touch & ~right_touch
  first_foot = torch.where(unclaimed & only_right, torch.zeros_like(first_foot), first_foot)
  first_foot = torch.where(unclaimed & only_left, torch.ones_like(first_foot), first_foot)
  setattr(env, state_attr, first_foot)

  wrong_foot_touch = ((first_foot == 0) & left_touch) | ((first_foot == 1) & right_touch)
  return wrong_foot_touch.float()


def standing_still_penalty(
  env: ManagerBasedRlEnv,
  anchor_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=()),
  vel_threshold: float = 0.15,
  state_attr: str = "contact_reward_claimed",
  timer_attr: str = "kick_timer",
) -> torch.Tensor:
  """Flat penalty for near-zero root speed before the ball has been touched
  (in the current ball "life" -- see ``first_object_contact_reward``'s
  ``contact_reward_claimed``, cleared on every ball reset, so this re-applies
  after every kick too, not just at episode start) and outside the post-kick
  window (``env.kick_timer`` > 0, see ``post_kick_velocity_penalty``), which
  wants the opposite -- the robot settling, not moving toward the
  (already-struck) ball.

  Note: ``contact_reward_claimed`` is only ever set by
  ``first_object_contact_reward``, which this task doesn't register as an
  active reward term -- so that gate is currently a no-op (always "not
  touched yet") and ``timer_attr`` is what actually keeps this from fighting
  ``post_kick_stop`` during the post-kick window.

  Flat (not proportional to how slow) so it can't be cheaply "paid off" by
  drifting just above zero -- either the robot is genuinely moving toward the
  ball or it eats the full penalty. Counters the standing-still local optimum
  (avoiding fall/wrong-foot penalties by simply not doing anything) that kept
  showing up even after several rounds of reward-scale fixes.
  """
  robot: Entity = env.scene[anchor_cfg.name]
  speed = torch.norm(robot.data.body_link_lin_vel_w[:, anchor_cfg.body_ids[0], :2], dim=-1)
  claimed = getattr(env, state_attr, None)
  not_touched_yet = torch.ones_like(speed, dtype=torch.bool) if claimed is None else ~claimed
  timer = getattr(env, timer_attr, None)
  not_post_kick = torch.ones_like(speed, dtype=torch.bool) if timer is None else timer == 0
  standing_still = speed < vel_threshold
  return (standing_still & not_touched_yet & not_post_kick).float()


def feet_air_time_pre_kick(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  threshold_min: float = 0.05,
  threshold_max: float = 0.5,
  timer_attr: str = "kick_timer",
) -> torch.Tensor:
  """mjlab's ``feet_air_time`` (+1 per foot whose current swing lasts
  threshold_min..threshold_max s), but zero during the post-kick window
  (``env.kick_timer`` > 0): the robot should settle after the strike, not keep
  stepping for air-time reward.
  """
  from mjlab.tasks.velocity.mdp.rewards import feet_air_time

  reward = feet_air_time(
    env, sensor_name=sensor_name, threshold_min=threshold_min, threshold_max=threshold_max
  )
  timer = getattr(env, timer_attr, None)
  if timer is None:
    return reward
  return reward * (timer == 0).float()


def post_kick_velocity_penalty(
  env: ManagerBasedRlEnv,
  anchor_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=()),
  timer_attr: str = "kick_timer",
) -> torch.Tensor:
  """Penalize the anchor's own horizontal speed (squared) during the
  post-kick window (``env.kick_timer`` > 0, see ``kick_state_obs``) --
  encourages the robot to stop/settle after striking the ball instead of
  continuing to run through or past it. Zero outside the window.
  """
  robot: Entity = env.scene[anchor_cfg.name]
  vel_xy = robot.data.body_link_lin_vel_w[:, anchor_cfg.body_ids[0], :2]
  speed_sq = torch.sum(vel_xy * vel_xy, dim=-1)
  timer = getattr(env, timer_attr, None)
  if timer is None:
    return torch.zeros_like(speed_sq)
  return torch.where(timer > 0, speed_sq, torch.zeros_like(speed_sq))


# Reference speed used by kick_impact_reward's extra low-intensity boost
# below -- the intensity=0.5 point on the target-speed curve.
KICK_REFERENCE_SPEED = 4.0
# How much slow_kick_extra_boost amplifies the "reward for a slow, precise
# kick" signal, applied to the excess above 1.0 so it stays exactly 1.0
# (unchanged) at/above KICK_REFERENCE_SPEED -- see kick_impact_reward.
SLOW_KICK_BOOST_MULTIPLIER = 5.0


def kick_intensity_to_target_speed(intensity: torch.Tensor) -> torch.Tensor:
  """Continuous, nonlinear map from a per-life commanded kick intensity in
  [0, 1] (``env.kick_intensity``, see ``kick_contact_cycle``/
  ``_place_ball_near_robot``, mdp/events.py) to a target ball speed in m/s:
  intensity=0.0 -> 2 m/s (the minimum -- a bare touch below this isn't worth
  distinguishing from noise), intensity=0.5 -> 4 m/s (``KICK_REFERENCE_SPEED``),
  intensity=1.0 -> +inf (an "as hard as possible" kick, no speed cap at all).

  Solved from ``target(x) = a/(1-x)`` given ``target(0)=2`` and
  ``target(0.5)=4``: ``a=2`` (the ``b`` term used by an earlier version of
  this curve turned out to be exactly 0 once the floor moved from 1 to 2
  m/s). At ``x=1`` this is a literal division by zero, which torch resolves
  to ``+inf`` for a float tensor rather than raising -- and every consumer
  below stays well-defined at ``+inf`` (``tanh(inf) == 1``, ``clamp(-inf,
  min=0) == 0``, no NaNs), so no artificial cap is needed to represent
  "infinitely strong".
  """
  return 2.0 / (1.0 - intensity)


def kick_speed_cap_penalty(
  env: ManagerBasedRlEnv,
  ball_cfg: SceneEntityCfg,
  timer_attr: str = "kick_timer",
  intensity_attr: str = "kick_intensity",
) -> torch.Tensor:
  """Penalize the ball going faster than the commanded intensity's target
  speed (``kick_intensity_to_target_speed(env.kick_intensity)``) during the
  post-kick window (``env.kick_timer`` > 0).

  Grows linearly past the target speed (like ``foot_base_proximity_penalty``),
  0 at or under it, so a full miss is not required to avoid the penalty --
  only staying under the speed cap is. At ``env.kick_intensity`` near 1.0 the
  target speed is astronomically high (see ``kick_intensity_to_target_speed``),
  so this is effectively inert on a maximum-intensity trial -- replaces the
  old fixed strong/weak split, where a strong trial was hard-exempted from any
  penalty; now it's just never close to reachable instead.
  """
  ball: Entity = env.scene[ball_cfg.name]
  ball_speed = torch.norm(ball.data.root_link_lin_vel_w[:, :2], dim=-1)
  timer = getattr(env, timer_attr, None)
  intensity = getattr(env, intensity_attr, None)
  if timer is None or intensity is None:
    return torch.zeros_like(ball_speed)
  target_speed = kick_intensity_to_target_speed(intensity)
  excess = torch.clamp(ball_speed - target_speed, min=0.0)
  active = timer > 0
  return torch.where(active, excess, torch.zeros_like(excess))


def foot_medial_alignment(
  foot_pos_xy: torch.Tensor,
  foot_quat: torch.Tensor,
  ball_pos_xy: torch.Tensor,
  medial_sign: float,
) -> torch.Tensor:
  """Cosine alignment in [-1, 1] between a foot's medial (inside) axis and the
  foot->ball direction: +1 = inside of foot points straight at the ball (ideal
  side-foot kick), 0 = front/back of foot, -1 = outside/lateral edge.

  ``medial_sign``: whether the body's local +Y axis is the medial (inside)
  direction for this foot. Empirically, piplus.xml's l_/r_ankle_roll_link share
  local +Y == world +Y at zero joint angles, but the left foot sits on the +Y
  side and the right on the -Y side -- so +Y is medial for the right foot
  (medial_sign=+1) and lateral for the left (medial_sign=-1).

  Shared by ``foot_medial_alignment_penalty`` (this module) and the
  ``kick_contact_cycle`` event (mdp/events.py), which freezes this value at the
  moment of contact as ``kick_impact_reward``'s style multiplier.
  """
  to_ball = ball_pos_xy - foot_pos_xy
  direction = to_ball / (torch.norm(to_ball, dim=-1, keepdim=True) + 1e-6)
  local_y = torch.tensor(
    [0.0, medial_sign, 0.0], device=foot_quat.device
  ).expand(foot_quat.shape[0], 3)
  medial_w = quat_apply(foot_quat, local_y)
  medial_xy = medial_w[:, :2]
  medial_xy = medial_xy / (torch.norm(medial_xy, dim=-1, keepdim=True) + 1e-6)
  return torch.sum(medial_xy * direction, dim=-1)


def _kick_dir_factor(
  ball_vel_xy: torch.Tensor, kick_dir: torch.Tensor, sigma: float
) -> torch.Tensor:
  """Signed direction quality in [-1, 1]: +1 exact match with the target
  direction, 0 at the angular-tolerance boundary, -1 opposite. Mirrors
  mjxperiment kick.py's ``_kick_dir_factor`` exactly: a Gaussian centered on
  the target direction, remapped from [0,1] to [-1,1] so kicks worse than the
  tolerance actively score negative rather than merely "less positive".
  """
  speed = torch.norm(ball_vel_xy, dim=-1)
  direction = ball_vel_xy / (speed.unsqueeze(-1) + 1e-6)
  cos_angle = torch.clamp(torch.sum(direction * kick_dir, dim=-1), -1.0, 1.0)
  angle_err = torch.acos(cos_angle)
  f_dir = torch.exp(-0.5 * torch.square(angle_err / sigma))
  return (f_dir - 0.5) * 2.0


def kick_impact_reward(
  env: ManagerBasedRlEnv,
  ball_cfg: SceneEntityCfg,
  vel_weight: float = 1.0,
  height_weight: float = 1.0,
  saturation_scale: float = 5.0,
  dir_sigma: float = 0.5,
) -> torch.Tensor:
  """Reward ball speed + height while a post-contact reward window is open,
  scaled by how well the foot was aligned with the ball at the moment of
  contact (so a proper side-foot kick earns much more than a toe-poke/front
  kick for the same ball speed/height) AND by how well the ball's resulting
  direction matches the target (``env.kick_dir_world``) -- a kick outside the
  direction tolerance doesn't just earn less, it goes negative (see
  ``_kick_dir_factor``), so direction can't be ignored in favor of raw power.

  Raw ``vel_weight*speed + height_weight*height`` is unbounded and was
  swamping the AMP style term (hard-capped to ``[0, amp_reward_coef]``) in the
  overall PPO reward -- the discriminator's contribution became numerically
  irrelevant regardless of its lerp weight. ``tanh(raw / saturation_scale)``
  smoothly bounds this term to [0, 1) (near-linear for small raw, saturating
  as it grows), so with the reward term's outer ``weight`` set to 2.0 the
  hardest possible kick still only reaches ~2 -- the same order of magnitude as
  the other reward terms instead of dwarfing them.

  ``dir_sigma`` is meant to be narrowed over training via a curriculum
  (``anneal_reward_param_linear``, mdp/curriculums.py) alongside
  ``kick_direction_reward``'s own sigma -- generous early (a wide "doesn't
  count against you" cone) so the robot can discover kicking at all, then
  tightening to demand real directional accuracy for full credit.

  The window (``env.kick_timer``, steps remaining), the frozen style
  multiplier (``env.kick_style`` in [0, 1], see ``foot_medial_alignment``),
  and the frozen foot-correctness flag (``env.kick_foot_correct``, see
  ``select_kick_foot_is_left``) are owned and set by the
  ``kick_contact_cycle`` event (mdp/events.py) -- opened on ball contact,
  held for a few seconds so the robot can "farm" reward from the kick's
  aftermath, then the event resets the ball. This function just reads that
  shared per-env state; it holds no state of its own. Gated on
  ``kick_foot_correct`` too: a kick with the wrong foot (per the current
  ball position/target angle) shouldn't also collect this reward on top of
  ``ball_kick_contact_reward``'s penalty for the same touch.

  A low-intensity life (``env.kick_intensity`` near 0, see
  ``kick_contact_cycle``) is deliberately capped to a slow ball speed
  (``kick_speed_cap_penalty``), so at low intensity this term earns much
  less purely from lower speed -- left alone, the policy learns to skip
  attempting soft kicks rather than take a real ball-approach risk for a
  small reward. Two multiplicative boosts compensate:

  - ``equalizing_boost = 1 / tanh(target_speed(intensity) * vel_weight /
    saturation_scale)``: the reciprocal of how much this term's own
    ``tanh`` saturation discounts a perfectly-hit kick AT the commanded
    target speed, so a well-placed kick at any intensity would otherwise
    score about the same. 1.0 at ``intensity=1`` (target speed +inf, tanh
    saturates to 1 -- matches the old strong-kick behavior exactly).
  - ``slow_kick_extra_boost = 1 + SLOW_KICK_BOOST_MULTIPLIER * (clamp(
    KICK_REFERENCE_SPEED / target_speed, min=1.0) - 1)``: deliberately
    breaks that equalization in favor of low intensity on top of it -- the
    multiplier amplifies the excess above 1.0 so the boost stays exactly
    1.0 (no change) at/above ``KICK_REFERENCE_SPEED`` (4 m/s), but reaches
    ``1 + SLOW_KICK_BOOST_MULTIPLIER`` at the 2 m/s floor -- so soft,
    precise kicks are worth dramatically more than just "equal to a hard
    kick", giving the policy a strong incentive to learn power control
    rather than just always kicking as hard as it can get away with.
  """
  ball: Entity = env.scene[ball_cfg.name]
  timer = getattr(env, "kick_timer", None)
  ball_vel_xy = ball.data.root_link_lin_vel_w[:, :2]
  ball_speed = torch.norm(ball_vel_xy, dim=-1)
  if timer is None:
    return torch.zeros_like(ball_speed)
  ball_height = torch.clamp(ball.data.root_link_pos_w[:, 2] - BALL_RADIUS, min=0.0)
  active = timer > 0
  foot_correct = getattr(env, "kick_foot_correct", None)
  if foot_correct is not None:
    active = active & foot_correct
  style = getattr(env, "kick_style", None)
  style = torch.ones_like(ball_speed) if style is None else style
  raw = vel_weight * ball_speed + height_weight * ball_height
  bounded = torch.tanh(raw / saturation_scale)

  kick_dir = getattr(env, "kick_dir_world", None)
  dir_factor = (
    torch.ones_like(ball_speed)
    if kick_dir is None
    else _kick_dir_factor(ball_vel_xy, kick_dir, dir_sigma)
  )
  intensity = getattr(env, "kick_intensity", None)
  if intensity is None:
    boost = torch.ones_like(ball_speed)
  else:
    target_speed = kick_intensity_to_target_speed(intensity)
    target_saturation = torch.clamp(
      torch.tanh(target_speed * vel_weight / saturation_scale), min=1e-3
    )
    equalizing_boost = 1.0 / target_saturation
    # Extra reward for a well-executed SLOW kick, on top of the equalizing
    # boost above: floored at 1.0 (never reduces a kick at/above
    # KICK_REFERENCE_SPEED), then the excess above 1.0 is amplified by
    # SLOW_KICK_BOOST_MULTIPLIER -- reaching 1+SLOW_KICK_BOOST_MULTIPLIER at
    # the minimum target speed (2 m/s) -- deliberately breaks the "any
    # intensity scores about the same" equalization above in favor of low
    # intensity, so the policy has a strong incentive to learn precise
    # soft-kick control instead of defaulting to full power whenever it can
    # get away with it.
    slow_kick_ratio = torch.clamp(KICK_REFERENCE_SPEED / target_speed, min=1.0)
    slow_kick_extra_boost = 1.0 + SLOW_KICK_BOOST_MULTIPLIER * (slow_kick_ratio - 1.0)
    boost = equalizing_boost * slow_kick_extra_boost
  return torch.where(active, style * bounded * dir_factor * boost, torch.zeros_like(ball_speed))


def kick_direction_reward(
  env: ManagerBasedRlEnv,
  ball_cfg: SceneEntityCfg,
  sigma: float = 0.5,
  min_ball_speed: float = 0.1,
) -> torch.Tensor:
  """Reward/penalize the ball's post-kick velocity direction against a
  randomly sampled per-env target (``env.kick_dir_world``, a world-frame unit
  vector resampled every time the ball is repositioned -- see
  ``_sample_kick_dir``/``_place_ball_near_robot`` in mdp/events.py).

  Signed via ``_kick_dir_factor``: +1 for an exact match, 0 at the tolerance
  boundary, down to -1 for the opposite direction -- a kick outside the
  tolerance is an active penalty, not just a missed reward. Gated to the same
  post-contact window as ``kick_impact_reward`` and to the ball actually
  moving (a stationary ball has no meaningful "direction"). ``sigma`` (the
  angular tolerance, radians) is meant to be narrowed over training via a
  curriculum (``anneal_reward_param_linear``, mdp/curriculums.py).
  """
  ball: Entity = env.scene[ball_cfg.name]
  timer = getattr(env, "kick_timer", None)
  kick_dir = getattr(env, "kick_dir_world", None)
  ball_vel_xy = ball.data.root_link_lin_vel_w[:, :2]
  ball_speed = torch.norm(ball_vel_xy, dim=-1)
  if timer is None or kick_dir is None:
    return torch.zeros_like(ball_speed)
  dir_factor = _kick_dir_factor(ball_vel_xy, kick_dir, sigma)
  active = (timer > 0) & (ball_speed > min_ball_speed)
  return torch.where(active, dir_factor, torch.zeros_like(dir_factor))


def foot_medial_alignment_penalty(
  env: ManagerBasedRlEnv,
  ball_cfg: SceneEntityCfg,
  foot_cfg: SceneEntityCfg,
  medial_sign: float,
  close_dist: float = 0.5,
  ready_attr: str | None = None,
) -> torch.Tensor:
  """Penalize the foot's inside (medial) edge not facing the ball when close.

  Targets the "kicked with the front of the foot instead of the side" failure
  mode: only active within ``close_dist`` of the ball, penalty = 1 - cos(angle
  between the foot's medial axis and the foot->ball direction), so 0 when the
  inside of the foot points straight at the ball and up to 2 when it faces
  directly away.

  ``ready_attr`` is an optional extra gate: if set to an attribute name that
  exists on ``env`` and is truthy for a given env, the penalty only applies
  while that flag is set. Unused by the kick task (no such gating attribute
  is set there anymore, so this fires whenever close to the ball regardless
  of what the robot is doing).
  """
  robot: Entity = env.scene[foot_cfg.name]
  ball: Entity = env.scene[ball_cfg.name]

  foot_pos = robot.data.body_link_pos_w[:, foot_cfg.body_ids[0], :2]
  foot_quat = robot.data.body_link_quat_w[:, foot_cfg.body_ids[0]]
  dist = torch.norm(ball.data.root_link_pos_w[:, :2] - foot_pos, dim=-1)

  align = foot_medial_alignment(foot_pos, foot_quat, ball.data.root_link_pos_w[:, :2], medial_sign)
  misalign = 1.0 - torch.clamp(align, -1.0, 1.0)
  active = dist < close_dist
  if ready_attr is not None:
    ready = getattr(env, ready_attr, None)
    if ready is not None:
      active = active & ready
  return misalign * active.float()


def self_collision_cost(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  force_threshold: float = 10.0,
) -> torch.Tensor:
  """Penalize self-collisions.

  When the sensor provides force history (from ``history_length > 0``),
  counts substeps where any contact force exceeds *force_threshold*.
  Falls back to the instantaneous ``found`` count otherwise.
  """
  sensor: ContactSensor = env.scene[sensor_name]
  data = sensor.data
  if data.force_history is not None:
    # force_history: [B, N, H, 3]
    force_mag = torch.norm(data.force_history, dim=-1)  # [B, N, H]
    hit = (force_mag > force_threshold).any(dim=1)  # [B, H]
    return hit.sum(dim=-1).float()  # [B]
  assert data.found is not None
  return data.found.squeeze(-1)




# --- Ball-stopping task ------------------------------------------------------
# Phases and flags come from ball_stop_cycle (mdp/events.py). That step event
# runs after the rewards, so every term here sees the phase of the previous
# step (one step = 0.02 s lag, the same for all terms).

_BS_IDLE, _BS_INCOMING, _BS_CONTACT, _BS_IGNORE = 0, 1, 2, 3


def _bs_phase_is(env: ManagerBasedRlEnv, phase: int) -> torch.Tensor:
  p = getattr(env, "bs_phase", None)
  if p is None:
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
  return p == phase


def _bs_stand_phase(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Phases where the robot should stand still: idle (ball not launched
  yet) and ignore (ball rolls away / across, see BS_IGNORE in events.py)."""
  return _bs_phase_is(env, _BS_IDLE) | _bs_phase_is(env, _BS_IGNORE)


def _base_planar_speed_sq(robot: Entity) -> torch.Tensor:
  """|v_xy|^2 + w_z^2 of the root (base_link), world frame."""
  v = robot.data.root_link_lin_vel_w[:, :2]
  w = robot.data.root_link_ang_vel_w[:, 2]
  return v.square().sum(-1) + w.square()


def ball_stop_idle_still(
  env: ManagerBasedRlEnv,
  std: float = 0.2,
  robot_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Idle phase (ball not launched yet) and ignore phase (ball launched
  away / across, see BS_IGNORE): exp(-(|v_xy|^2 + w_z^2) / std^2) of the
  base, so standing still scores 1. 0 in the other phases."""
  robot: Entity = env.scene[robot_cfg.name]
  r = torch.exp(-_base_planar_speed_sq(robot) / std**2)
  return r * _bs_stand_phase(env).float()


def ball_stop_idle_displacement(
  env: ManagerBasedRlEnv,
  tolerance: float = 0.25,
  robot_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Idle and ignore phase: how far (m) the base has moved away from where
  it stood at the episode start (env.bs_start_xy), beyond ``tolerance``. Use
  with a negative weight: the robot must stay in place until the ball is
  launched, not walk to the ball early, and must not follow a ball that
  rolls away or across (BS_IGNORE).

  The tolerance absorbs the drift right after reset: episodes start from
  walk/run clip frames (RSI), so the robot may still be moving a bit.
  """
  robot: Entity = env.scene[robot_cfg.name]
  start = getattr(env, "bs_start_xy", None)
  if start is None:
    return torch.zeros(env.num_envs, device=env.device)
  d = torch.norm(robot.data.root_link_pos_w[:, :2] - start, dim=-1)
  return torch.clamp(d - tolerance, min=0.0) * _bs_stand_phase(env).float()


def ball_stop_intercept(
  env: ManagerBasedRlEnv,
  max_speed: float = 0.5,
  on_line_tol: float = 0.05,
  start_line_tol: float = 0.15,
  lateral_only: bool = True,
  target_on_start_line: bool = False,
  robot_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Incoming phase: reward for stepping SIDEWAYS into the ball's path.

  ``target_on_start_line=True``: the target is where the ball's path
  crosses the START LINE (through env.bs_start_xy, perpendicular to the
  start heading env.bs_start_fwd), i.e. the aim point of
  ball_stop_cycle(aim_on_start_line=True). Only the base velocity ALONG the
  start line toward that point counts, ``on_line_tol`` is the distance to
  it along the start line and ``start_line_tol`` the distance to the start
  line along the start heading. False: the old target, the foot of the
  perpendicular from the start position onto the path, approached across
  the path (differs by offset * sin(angle) along the path for oblique
  balls).

  ``lateral_only=False`` restores the original version: reward for moving
  toward the closest point on the ball's path (any direction, so also
  toward the ball), and 1 within ``on_line_tol`` of the path anywhere along
  it. ``start_line_tol`` is then ignored.

  Target: where the ball's path (the straight launch line,
  env.bs_launch_origin + t * env.bs_launch_dir) crosses the lateral line
  through the robot's start position (env.bs_start_xy, perpendicular to the
  launch direction). Only the base velocity across the ball's path, toward
  the target, counts: clipped to [0, ``max_speed``] and normalized to [0, 1].
  Moving along the path (toward the ball or back) earns nothing.

  1 when within ``on_line_tol`` of the path AND within ``start_line_tol`` of
  the start line along the path (so standing on the path after running
  toward the ball does not pay). 0 in the other phases.
  """
  robot: Entity = env.scene[robot_cfg.name]
  incoming = _bs_phase_is(env, _BS_INCOMING)
  if not incoming.any():
    return torch.zeros(env.num_envs, device=env.device)
  p = robot.data.root_link_pos_w[:, :2]
  o, d = env.bs_launch_origin, env.bs_launch_dir
  if not lateral_only:
    closest = o + d * ((p - o) * d).sum(-1, keepdim=True)
    to_line = closest - p
    dist = torch.norm(to_line, dim=-1)
    u = to_line / dist.clamp(min=1e-6).unsqueeze(-1)
    v_toward = (robot.data.root_link_lin_vel_w[:, :2] * u).sum(-1)
    r = torch.clamp(v_toward, 0.0, max_speed) / max_speed
    r = torch.where(dist < on_line_tol, torch.ones_like(r), r)
    return r * incoming.float()
  if target_on_start_line:
    fwd = env.bs_start_fwd
    n = torch.stack([-fwd[:, 1], fwd[:, 0]], dim=-1)  # along the start line
    # o + t*d on the start line: (o + t*d - start) . fwd = 0. Stop balls
    # cross the start line (path angle <= ~70 deg), so |d . fwd| is well
    # above 0; the clamp only guards against division by zero.
    d_fwd = (d * fwd).sum(-1)
    d_fwd = torch.where(d_fwd.abs() < 1e-3, torch.full_like(d_fwd, -1e-3), d_fwd)
    t = ((env.bs_start_xy - o) * fwd).sum(-1) / d_fwd
    target = o + d * t.unsqueeze(-1)
    # Signed distance to the crossing point along the start line, and the
    # offset from the start line along the start heading.
    lat_err = ((target - p) * n).sum(-1)
    along = ((p - env.bs_start_xy) * fwd).sum(-1)
  else:
    n = torch.stack([-d[:, 1], d[:, 0]], dim=-1)  # lateral unit vector
    target = o + d * ((env.bs_start_xy - o) * d).sum(-1, keepdim=True)
    lat_err = ((target - p) * n).sum(-1)  # signed lateral distance to the path
    along = ((p - env.bs_start_xy) * d).sum(-1)  # offset from start line
  v_lat = (robot.data.root_link_lin_vel_w[:, :2] * n).sum(-1)
  v_toward = v_lat * torch.sign(lat_err)
  r = torch.clamp(v_toward, 0.0, max_speed) / max_speed
  on_target = (lat_err.abs() < on_line_tol) & (along.abs() < start_line_tol)
  r = torch.where(on_target, torch.ones_like(r), r)
  return r * incoming.float()


def ball_stop_contact(env: ManagerBasedRlEnv) -> torch.Tensor:
  """One-shot: 1 in the step after the first robot-ball contact."""
  flag = getattr(env, "bs_new_contact", None)
  if flag is None:
    return torch.zeros(env.num_envs, device=env.device)
  return flag.float()


def ball_stop_contact_medial(
  env: ManagerBasedRlEnv,
  ball_cfg: SceneEntityCfg,
  contact_sensor_name: str,
  foot_sensor_names: tuple[str, str],
  robot_cfg: SceneEntityCfg = SceneEntityCfg(
    "robot", body_names=("l_ankle_roll_link", "r_ankle_roll_link")
  ),
) -> torch.Tensor:
  """One-shot at the first robot-ball contact: how well the INSIDE of a
  foot met the ball, in [0, 1].

  For each foot that touches the ball in that step (``foot_sensor_names``,
  any substep), ``clamp(foot_medial_alignment, 0, 1)``: 1 when the inside of
  the foot faces the ball, 0 for toe/heel or outside. Either foot counts;
  with both, the better one. 0 when the first contact is not with a foot.

  The rewards run before the ``ball_stop_cycle`` event in a step, so the
  first contact is the step in which ``contact_sensor_name`` touches while
  the phase is still "incoming" (``bs_new_contact`` is only set afterwards,
  when the foot sensors may already show the next step).
  ``robot_cfg``: the two foot bodies; medial sign -1 for "l_*", +1 otherwise.
  """
  if not hasattr(env, "bs_phase"):
    return torch.zeros(env.num_envs, device=env.device)
  first = contact_sensor_touched(env.scene[contact_sensor_name]) & _bs_phase_is(
    env, _BS_INCOMING
  )
  if not first.any():
    return torch.zeros(env.num_envs, device=env.device)
  out = torch.zeros(env.num_envs, device=env.device)
  for align, touched in _feet_medial_touch(
    env, ball_cfg, foot_sensor_names, robot_cfg
  ).values():
    out = torch.maximum(out, align * touched.float())
  return out * first.float()


def _feet_medial_touch(
  env: ManagerBasedRlEnv,
  ball_cfg: SceneEntityCfg,
  foot_sensor_names: tuple[str, str],
  robot_cfg: SceneEntityCfg,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
  """Per foot ("l_" / "r_"): (clamp(foot_medial_alignment, 0, 1), touched
  the ball in this step). ``robot_cfg``: the two foot bodies, matched to the
  sensors by the "l_" / "r_" prefix (medial sign -1 left, +1 right)."""
  robot: Entity = env.scene[robot_cfg.name]
  ball_xy = env.scene[ball_cfg.name].data.root_link_pos_w[:, :2]
  out = {}
  for i in robot_cfg.body_ids:
    side = "l_" if robot.body_names[i].startswith("l_") else "r_"
    sensor = next(n for n in foot_sensor_names if n.startswith(side))
    align = foot_medial_alignment(
      robot.data.body_link_pos_w[:, i, :2],
      robot.data.body_link_quat_w[:, i],
      ball_xy,
      -1.0 if side == "l_" else 1.0,
    ).clamp(0.0, 1.0)
    out[side] = (align, contact_sensor_touched(env.scene[sensor]))
  return out


def ball_stop_second_foot_contact(
  env: ManagerBasedRlEnv,
  ball_cfg: SceneEntityCfg,
  contact_sensor_name: str,
  foot_sensor_names: tuple[str, str],
  robot_cfg: SceneEntityCfg = SceneEntityCfg(
    "robot", body_names=("l_ankle_roll_link", "r_ankle_roll_link")
  ),
  medial_ratio: float = 0.4,
) -> torch.Tensor:
  """One-shot per ball: the second foot touches the ball too.

  From the first robot-ball contact on (same step detection as
  ``ball_stop_contact_medial``) until the ball cycle ends, the feet that
  touched the ball are tracked. In the step in which BOTH feet have touched
  (one after the other, or both in the same step), returns
  ``1 + medial_ratio * align``, with ``align`` the inside-of-foot alignment
  (clamp(foot_medial_alignment, 0, 1)) of the foot that completed the pair
  (the better one if both are new). With medial_ratio = w_medial / w_contact
  and weight w_contact / 2 this is half of bs_contact + bs_contact_medial.
  State: ``env.bs_feet_touched`` [N, 2] bool, ``env.bs_second_foot_done`` [N].
  """
  n, dev = env.num_envs, env.device
  if not hasattr(env, "bs_phase"):
    return torch.zeros(n, device=dev)
  if not hasattr(env, "bs_feet_touched"):
    env.bs_feet_touched = torch.zeros(n, 2, dtype=torch.bool, device=dev)
    env.bs_second_foot_done = torch.zeros(n, dtype=torch.bool, device=dev)
  first = contact_sensor_touched(env.scene[contact_sensor_name]) & _bs_phase_is(
    env, _BS_INCOMING
  )
  active = first | _bs_phase_is(env, _BS_CONTACT)
  # New ball or no contact yet: start over.
  env.bs_feet_touched[~active] = False
  env.bs_second_foot_done[~active] = False
  feet = _feet_medial_touch(env, ball_cfg, foot_sensor_names, robot_cfg)
  align = torch.stack([feet["l_"][0], feet["r_"][0]], dim=-1)
  touched = torch.stack([feet["l_"][1], feet["r_"][1]], dim=-1) & active[:, None]
  new = touched & ~env.bs_feet_touched
  env.bs_feet_touched |= touched
  done = env.bs_feet_touched.all(dim=-1) & ~env.bs_second_foot_done & active
  env.bs_second_foot_done |= done
  best_new = (align * new.float()).max(dim=-1).values
  return done.float() * (1.0 + medial_ratio * best_new)

def ball_behind_start(
  env: ManagerBasedRlEnv, ball: Entity, env_ids=slice(None), tol: float = 0.05
) -> torch.Tensor:
  """True where the ball is behind the robot's START pose: more than ``tol``
  meters behind the line through the start position (``env.bs_start_xy``)
  perpendicular to the start heading (``env.bs_start_fwd``). Uses only the
  pose at the episode start -- not the ball's launch direction and not where
  the robot is or faces now, so stepping back or turning does not move
  "behind". ``tol``: a ball stopped right at the start line (e.g. between
  the feet) still counts as in front."""
  rel = ball.data.root_link_pos_w[env_ids, :2] - env.bs_start_xy[env_ids]
  return (rel * env.bs_start_fwd[env_ids]).sum(-1) < -tol


def ball_behind_depth(
  env: ManagerBasedRlEnv, ball: Entity, env_ids=slice(None)
) -> torch.Tensor:
  """Signed distance (m) of the ball behind the line through the robot's
  START pose (see ``ball_behind_start``): > 0 behind, < 0 in front."""
  rel = ball.data.root_link_pos_w[env_ids, :2] - env.bs_start_xy[env_ids]
  return -(rel * env.bs_start_fwd[env_ids]).sum(-1)


def ball_stop_behind_shaping(
  env: ManagerBasedRlEnv,
  ball_cfg: SceneEntityCfg,
  gamma: float = 0.99,
  tol: float = 0.05,
  soft_width: float = 0.02,
  sat_dist: float = 0.2,
) -> torch.Tensor:
  """Potential-based shaping for "ball behind the start line".

  Potential ``Phi = -f(d)`` with ``d`` = ``ball_behind_depth`` - ``tol`` and
  ``f(d) = tanh(softplus_w(d) / sat_dist)``, ``softplus_w(d) =
  w * log(1 + exp(d / w))``, ``w = soft_width``. So f is ~0 in front of the
  line, rises smoothly around the tolerance (no step) and saturates at 1
  about ``sat_dist`` behind it: a ball 3 m behind is not much worse than one
  30 cm behind.

  Returns ``(gamma * Phi(s') - Phi(s)) / dt``. The reward manager multiplies
  by ``weight * dt``, so per episode the term sums to about
  ``weight * (Phi_T - Phi_0)``: with ``Phi_0 ~ 0`` (ball in front at the
  start) that is ``-weight * f(d_T)``, the potential at the episode end is
  NOT set to 0 on termination, so where the ball ends up counts. Every
  step in between: positive when the ball comes forward, negative when it
  rolls back. Use with a positive weight. Active in all phases (before
  contact the ball is in front, so Phi ~ 0)."""
  ball: Entity = env.scene[ball_cfg.name]
  if not hasattr(env, "bs_start_xy"):
    return torch.zeros(env.num_envs, device=env.device)
  d = ball_behind_depth(env, ball) - tol
  w = soft_width
  f = torch.tanh(w * torch.nn.functional.softplus(d / w) / sat_dist)
  phi = -f
  prev = getattr(env, "bs_behind_phi_prev", None)
  if prev is None:
    prev = phi.clone()
  # First step of an episode: the stored potential is from the last
  # episode's terminal state (rewards are computed before the reset).
  first = env.episode_length_buf <= 1
  # After a ball respawn (ball_stop_cycle) the start line is new as well.
  respawned = getattr(env, "bs_respawned", None)
  if respawned is not None:
    first = first | respawned
  prev = torch.where(first, phi, prev)
  env.bs_behind_phi_prev = phi.clone()
  r = (gamma * phi - prev) / env.step_dt
  # "Ignore" balls may lie / roll behind the start line: not the robot's
  # doing, no shaping.
  ignore = getattr(env, "bs_ignore", None)
  if ignore is not None:
    r = torch.where(ignore, torch.zeros_like(r), r)
  return r


def ball_stop_post_contact_ball_speed(
  env: ManagerBasedRlEnv,
  ball_cfg: SceneEntityCfg,
  behind_scale: float = 2.0,
  behind_tol: float = 0.05,
  lat_scale: float = 1.0,
  robot_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  follow_fwd: bool = False,
) -> torch.Tensor:
  """After contact: ball speed (m/s), times ``behind_scale`` while the ball
  is behind the robot's start position (``ball_behind_start``), so a ball
  that got through or past costs more than one in front.

  The speed is ``sqrt(v_fwd^2 + (lat_scale * v_lat)^2)``, split along the
  robot's current heading: with ``lat_scale`` > 1 a ball rolling sideways
  costs more than one rolling forward or back at the same speed
  (``lat_scale`` = 1: plain |v_xy|).

  ``follow_fwd``: the forward part is taken relative to the robot, fading
  back to absolute over the hold time:
  ``v_fwd_ball - (1 - s) * v_fwd_robot`` with s = time since the first
  contact / hold time in [0, 1]. Right after the contact the robot may walk
  after a ball rolling ahead; at the end the ball must lie still. The
  sideways part stays absolute. Use with a negative weight."""
  ball: Entity = env.scene[ball_cfg.name]
  vel = ball.data.root_link_lin_vel_w[:, :2]
  if lat_scale == 1.0 and not follow_fwd:
    speed = torch.norm(vel, dim=-1)
  else:
    robot: Entity = env.scene[robot_cfg.name]
    yaw = robot.data.heading_w
    cos, sin = torch.cos(yaw), torch.sin(yaw)
    v_fwd = vel[:, 0] * cos + vel[:, 1] * sin
    v_lat = -vel[:, 0] * sin + vel[:, 1] * cos
    if follow_fwd and hasattr(env, "bs_hold_steps"):
      rv = robot.data.root_link_lin_vel_w[:, :2]
      robot_fwd = rv[:, 0] * cos + rv[:, 1] * sin
      v_fwd = v_fwd - (1.0 - _bs_hold_progress(env)) * robot_fwd
    speed = torch.sqrt(v_fwd.square() + (lat_scale * v_lat).square())
  if not hasattr(env, "bs_start_xy"):
    return torch.zeros_like(speed)
  behind = ball_behind_start(env, ball, tol=behind_tol)
  scale = torch.where(behind, torch.full_like(speed, behind_scale), torch.ones_like(speed))
  return speed * scale * _bs_phase_is(env, _BS_CONTACT).float()


def _bs_hold_progress(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Time since the first contact / hold time, in [0, 1] (0 before it)."""
  s = env.bs_phase_steps.float() / env.bs_hold_steps.clamp(min=1).float()
  return s.clamp(0.0, 1.0) * _bs_phase_is(env, _BS_CONTACT).float()


def ball_stop_end_distance(
  env: ManagerBasedRlEnv,
  ball_cfg: SceneEntityCfg,
  fwd_range: tuple[float, float] = (0.15, 0.30),
  std_below: float = 0.15,
  std_above: float = 0.10,
  robot_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """After contact: the ball lies ``fwd_range`` (m) in front of the robot
  base (along its heading). 1 inside the range, a Gaussian outside it:
  ``exp(-(e / std)^2)`` with e the distance to the range, ``std_below``
  closer than the range (still fine), ``std_above`` farther (less). A ball
  behind the base (fwd < 0) gets little. Times the hold progress s (time
  since the first contact / hold time): weak right after the contact, full
  at the end of the hold time."""
  robot: Entity = env.scene[robot_cfg.name]
  ball: Entity = env.scene[ball_cfg.name]
  yaw = robot.data.heading_w
  d = ball.data.root_link_pos_w[:, :2] - robot.data.root_link_pos_w[:, :2]
  fwd = d[:, 0] * torch.cos(yaw) + d[:, 1] * torch.sin(yaw)
  lo, hi = fwd_range
  below = (lo - fwd).clamp(min=0.0) / std_below
  above = (fwd - hi).clamp(min=0.0) / std_above
  r = torch.exp(-(below.square() + above.square()))
  if not hasattr(env, "bs_hold_steps"):
    return torch.zeros_like(r)
  return r * _bs_hold_progress(env)


def ball_stop_post_contact_robot_motion(
  env: ManagerBasedRlEnv,
  robot_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """After contact: |v_xy|^2 + w_z^2 of the base. Use with a negative weight."""
  robot: Entity = env.scene[robot_cfg.name]
  return _base_planar_speed_sq(robot) * _bs_phase_is(env, _BS_CONTACT).float()


def ball_stop_foot_medial_alignment(
  env: ManagerBasedRlEnv,
  ball_cfg: SceneEntityCfg,
  close_dist: float = 0.3,
  robot_cfg: SceneEntityCfg = SceneEntityCfg(
    "robot", body_names=("l_ankle_roll_link", "r_ankle_roll_link")
  ),
) -> torch.Tensor:
  """Ball stop version of the kick's ``foot_medial_alignment_penalty``:
  ``1 - cos`` between the medial (inside) axis of the foot NEAREST to the
  ball and the foot->ball direction (0 = inside of the foot faces the ball,
  1 = front/back, 2 = outside). Only the nearer foot counts (the other one
  is not penalized for facing away), only while that foot is within
  ``close_dist`` of the ball and only in the incoming and contact phases.
  ``robot_cfg``: the two foot bodies; medial sign -1 for "l_*", +1 otherwise
  (see ``foot_medial_alignment``). Use with a negative weight."""
  robot: Entity = env.scene[robot_cfg.name]
  ball: Entity = env.scene[ball_cfg.name]
  ball_xy = ball.data.root_link_pos_w[:, :2]
  ids = robot_cfg.body_ids
  costs, dists = [], []
  for i in range(2):
    # body_ids come in model order, not in the order of body_names: take the
    # medial sign from the resolved body's name.
    sign = -1.0 if robot.body_names[ids[i]].startswith("l_") else 1.0
    pos = robot.data.body_link_pos_w[:, ids[i], :2]
    quat = robot.data.body_link_quat_w[:, ids[i]]
    align = foot_medial_alignment(pos, quat, ball_xy, sign)
    costs.append(1.0 - torch.clamp(align, -1.0, 1.0))
    dists.append(torch.norm(ball_xy - pos, dim=-1))
  left_nearer = dists[0] <= dists[1]
  cost = torch.where(left_nearer, costs[0], costs[1])
  dist = torch.where(left_nearer, dists[0], dists[1])
  phase_ok = _bs_phase_is(env, _BS_INCOMING) | _bs_phase_is(env, _BS_CONTACT)
  return cost * ((dist < close_dist) & phase_ok).float()


def ball_stop_feet_closed(
  env: ManagerBasedRlEnv,
  target_gap: float = 0.093,
  std: float = 0.03,
  sole_inset: float = 0.035,
  gate_full_dist: float = 0.10,
  gate_zero_dist: float = 0.50,
  robot_cfg: SceneEntityCfg = SceneEntityCfg(
    "robot", body_names=("l_ankle_roll_link", "r_ankle_roll_link")
  ),
) -> torch.Tensor:
  """Feet close together so the ball cannot end up between the legs.

  exp(-((gap - target_gap) / std)^2) on the gap between the inner sole
  edges, measured sideways (across the base heading): gap = lateral distance
  of the two ankle_roll_link origins - 2 * sole_inset (ankle origin -> inner
  sole edge, 0.025 m capsule offset + 0.01 m radius, piplus.xml).
  target_gap 0.093 = legs straight down (all joints 0); the home pose has
  0.131.

  Gated by how close the robot is to the ball's path: ``g = 1 -
  smoothstep(gate_full_dist, gate_zero_dist, r)``, ``r`` = lateral distance
  of the feet midpoint to the ball's line (env.bs_launch_origin/dir). So 1
  within 10 cm of the line, fading to 0 at 50 cm. Before the launch (idle)
  the line is the planned one through the start position, so a robot that
  already stands on it gets the reward from the start; after the launch it
  is the actual (aimed) line. After the first contact g = 1.
  """
  robot: Entity = env.scene[robot_cfg.name]
  feet = robot.data.body_link_pos_w[:, robot_cfg.body_ids, :2]
  yaw = robot.data.heading_w
  lateral = torch.stack([-torch.sin(yaw), torch.cos(yaw)], dim=-1)
  gap = ((feet[:, 0] - feet[:, 1]) * lateral).sum(-1).abs() - 2.0 * sole_inset
  r = torch.exp(-((gap - target_gap) / std).square())
  if not hasattr(env, "bs_launch_origin"):
    return torch.zeros_like(r)
  mid = feet.mean(dim=1)
  o, d = env.bs_launch_origin, env.bs_launch_dir
  rel = mid - o
  dist_line = (rel[:, 0] * d[:, 1] - rel[:, 1] * d[:, 0]).abs()
  g = 1.0 - _smoothstep(gate_full_dist, gate_zero_dist, dist_line)
  g = torch.where(_bs_phase_is(env, _BS_CONTACT), torch.ones_like(g), g)
  return r * g


def ball_stop_feet_spread(
  env: ManagerBasedRlEnv,
  max_dist: float = 0.42,
  robot_cfg: SceneEntityCfg = SceneEntityCfg(
    "robot", body_names=("l_ankle_roll_link", "r_ankle_roll_link")
  ),
) -> torch.Tensor:
  """Feet too far apart (very wide sideways step / split or long lunge):
  ``relu(d - max_dist)`` with ``d`` the horizontal distance between the two
  ankle_roll_link origins (m). 0 up to ``max_dist``, so normal stances and
  steps cost nothing; beyond it the cost grows linearly, the same gradient
  back to ``max_dist`` right from the threshold. All phases. Use with a
  negative weight.
  """
  robot: Entity = env.scene[robot_cfg.name]
  feet = robot.data.body_link_pos_w[:, robot_cfg.body_ids, :2]
  d = torch.norm(feet[:, 0] - feet[:, 1], dim=-1)
  return torch.clamp(d - max_dist, min=0.0)


def ball_stop_post_contact_feet_gap(
  env: ManagerBasedRlEnv,
  target_gap: float = 0.093,
  sole_inset: float = 0.035,
  ramp: bool = True,
  robot_cfg: SceneEntityCfg = SceneEntityCfg(
    "robot", body_names=("l_ankle_roll_link", "r_ankle_roll_link")
  ),
) -> torch.Tensor:
  """After contact: wide stance, ``relu(gap - target_gap)`` (m), with gap
  the sideways distance between the inner sole edges as in
  ``ball_stop_feet_closed``. Linear, so the gradient toward closed feet is
  the same however wide the stance (the Gaussian of bs_feet_closed is flat
  there). ``ramp``: times the hold progress s (0 right after the first
  contact, 1 at the end of the hold time), so stopping the ball comes first
  and closing the feet after. Only in the contact phase. Use with a negative
  weight.
  """
  robot: Entity = env.scene[robot_cfg.name]
  feet = robot.data.body_link_pos_w[:, robot_cfg.body_ids, :2]
  yaw = robot.data.heading_w
  lateral = torch.stack([-torch.sin(yaw), torch.cos(yaw)], dim=-1)
  gap = ((feet[:, 0] - feet[:, 1]) * lateral).sum(-1).abs() - 2.0 * sole_inset
  r = torch.clamp(gap - target_gap, min=0.0) * _bs_phase_is(env, _BS_CONTACT).float()
  if ramp and hasattr(env, "bs_hold_steps"):
    r = r * _bs_hold_progress(env)
  return r


def ball_stop_success(env: ManagerBasedRlEnv) -> torch.Tensor:
  """One-shot: 1 in the step the episode ends successfully (same flag as the
  ball_stop_success termination)."""
  flag = getattr(env, "bs_success", None)
  if flag is None:
    return torch.zeros(env.num_envs, device=env.device)
  return flag.float()


def terminated_by(env: ManagerBasedRlEnv, term_names: list[str]) -> torch.Tensor:
  """1 if any of the named termination terms fired this step. Replaces
  is_terminated where some terminations (e.g. success) must not be
  penalized."""
  out = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
  for name in term_names:
    out |= env.termination_manager.get_term(name)
  return out.float()
