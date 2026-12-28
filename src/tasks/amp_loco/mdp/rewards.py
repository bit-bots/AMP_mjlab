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


def ball_missed_penalty(env: ManagerBasedRlEnv) -> torch.Tensor:
  """1 in the step after a ball that was shot at the robot passed it
  untouched (``env.ball_missed``, set by ``kick_contact_cycle``), else 0.
  Use a negative weight. The value is given once per miss, so the weight is
  large (the reward manager multiplies by the step time)."""
  missed = getattr(env, "ball_missed", None)
  if missed is None:
    return torch.zeros(env.num_envs, device=env.device)
  return missed.float()


def ball_path_geometry(
  robot_xy: torch.Tensor, ball_xy: torch.Tensor, ball_vel_xy: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Position of the robot relative to the straight path of a rolling ball.

  All inputs are world xy tensors of shape (N, 2). The path is the line through
  the ball position along the ball velocity. Returns:

  - ``along`` (N,): distance (m) from the ball to the point on the path next to
    the robot, along the ball velocity. It is positive while the ball has not
    reached that point.
  - ``dist`` (N,): distance (m) from the robot to the path.
  - ``to_path`` (N, 2): unit vector from the robot to the closest point on the
    path. It is zero if the robot is on the path.
  """
  speed = torch.norm(ball_vel_xy, dim=-1, keepdim=True)
  direction = ball_vel_xy / torch.clamp(speed, min=1e-6)
  rel = robot_xy - ball_xy
  along = (rel * direction).sum(dim=-1)
  perp = rel - along.unsqueeze(-1) * direction
  dist = torch.norm(perp, dim=-1)
  to_path = -perp / torch.clamp(dist, min=1e-6).unsqueeze(-1)
  return along, dist, to_path


def intercept_path_reward_from_state(
  robot_xy: torch.Tensor,
  robot_vel_xy: torch.Tensor,
  ball_xy: torch.Tensor,
  ball_vel_xy: torch.Tensor,
  active: torch.Tensor,
  min_along: float,
  deadband: float,
  ramp: float,
  max_speed: float,
) -> torch.Tensor:
  """Pure tensor part of ``intercept_path_reward``. See there."""
  along, dist, to_path = ball_path_geometry(robot_xy, ball_xy, ball_vel_xy)
  # Speed of the robot toward the path (m/s). Negative if it moves away.
  v_toward = (robot_vel_xy * to_path).sum(dim=-1)
  # Speed that is paid: zero in the lane (dist <= deadband), then up to
  # max_speed at ``ramp`` m outside of the lane.
  paid_speed = max_speed * torch.clamp((dist - deadband) / ramp, 0.0, 1.0)
  reward = torch.clamp(torch.minimum(v_toward, paid_speed), min=-max_speed)
  # No reward and no penalty in the lane, and no reward after the ball passed.
  valid = active & (along > min_along) & (dist > deadband)
  return torch.where(valid, reward, torch.zeros_like(reward))


def intercept_path_reward(
  env: ManagerBasedRlEnv,
  object_cfg: SceneEntityCfg,
  anchor_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=()),
  min_ball_speed: float = 1.0,
  min_along: float = 0.3,
  deadband: float = 0.2,
  ramp: float = 0.6,
  max_speed: float = 1.5,
) -> torch.Tensor:
  """Reward the robot for moving toward the path of a fast shot ball.

  Active only while the ball of this life was shot at the robot
  (``env.ball_is_shot``), has no foot touch yet, rolls faster than
  ``min_ball_speed`` (m/s) and has not yet reached the robot (the robot is more
  than ``min_along`` m ahead of the ball along its velocity). The goal is a
  line and not a point: the robot is paid for the speed of its anchor
  perpendicular to the ball path, toward the path, as in
  ``move_along_approach_field``. reward = ``min(v_toward, paid_speed)``, with
  ``paid_speed`` zero at ``deadband`` m from the path and ``max_speed`` at
  ``ramp`` m further out. Motion away from the path gives a negative value
  (down to ``-max_speed``). Inside the lane the reward is zero.
  """
  robot: Entity = env.scene[anchor_cfg.name]
  ball: Entity = env.scene[object_cfg.name]
  is_shot = getattr(env, "ball_is_shot", None)
  if is_shot is None:
    return torch.zeros(env.num_envs, device=env.device)
  ball_vel = ball.data.root_link_lin_vel_w[:, :2]
  fast = torch.norm(ball_vel, dim=-1) > min_ball_speed
  active = is_shot & ~env.ball_touched & fast
  body = anchor_cfg.body_ids[0]
  return intercept_path_reward_from_state(
    robot.data.body_link_pos_w[:, body, :2],
    robot.data.body_link_lin_vel_w[:, body, :2],
    ball.data.root_link_pos_w[:, :2],
    ball_vel,
    active,
    min_along,
    deadband,
    ramp,
    max_speed,
  )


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
  slow_boost: float = 0.0,
) -> torch.Tensor:
  """Reward the anchor's velocity along the approach field (see
  ``approach_field``).

  The field lives in the ball frame with the target kick direction
  (``env.kick_dir_world``) as +x, taken at the anchor's position. reward =
  ``min(v . u, |field speed|)`` with ``u`` the unit field direction: speed
  along the field is paid up to the field's own speed (which falls to zero at
  the slot), and motion against the field is penalized linearly. Uses the
  anchor's linear velocity, so turning in place earns nothing.

  ``slow_boost`` scales the reward for weak kicks: the factor is
  ``1 + slow_boost * w`` with ``w`` = 1 at the slowest target speed
  (``KICK_MIN_TARGET_SPEED``) and 0 at ``KICK_REFERENCE_SPEED`` and above.
  A slow kick needs a precise, calm approach, so the approach counts more.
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
  reward = torch.minimum(along, field_speed)
  intensity = getattr(env, "kick_intensity", None)
  if slow_boost > 0.0 and intensity is not None:
    v_target = kick_intensity_to_target_speed(intensity)
    w = torch.clamp(
      (KICK_REFERENCE_SPEED - v_target) / (KICK_REFERENCE_SPEED - KICK_MIN_TARGET_SPEED),
      0.0, 1.0,
    )
    reward = reward * (1.0 + slow_boost * w)
  return reward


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


def short_swing_penalty(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  min_air_time: float = 0.3,
) -> torch.Tensor:
  """Penalty for a swing that ends shorter than ``min_air_time`` seconds.

  The penalty is given once per swing, at the first step with ground contact.
  Per foot, it is the squared shortfall ``((min_air_time - air_time) /
  min_air_time) ** 2``, so it is 1 for a swing of almost 0 s and 0 for a
  swing of ``min_air_time`` or more. The first contact after a reset has no
  swing before it (``last_air_time`` is 0) and gives no penalty. The penalty also holds in the post-kick window.

  The reward manager multiplies the value by the step time, so the weight must
  be large (the value is only non-zero for one step per swing).
  """
  from mjlab.sensor import ContactSensor

  sensor: ContactSensor = env.scene[sensor_name]
  data = sensor.data
  assert data.last_air_time is not None
  landed = sensor.compute_first_contact(env.step_dt) & (data.last_air_time > 0.0)
  shortfall = torch.clamp(min_air_time - data.last_air_time, min=0.0) / min_air_time
  return torch.sum(torch.square(shortfall) * landed.float(), dim=1)


def post_kick_velocity_penalty(
  env: ManagerBasedRlEnv,
  anchor_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=()),
  timer_attr: str = "kick_timer",
  delay_s: float = 0.0,
  window_s: float = 1.0,
) -> torch.Tensor:
  """Penalize the anchor's own horizontal speed (squared) during the
  post-kick window (``env.kick_timer`` > 0, see ``kick_state_obs``) --
  encourages the robot to stop/settle after striking the ball instead of
  continuing to run through or past it. Zero outside the window.

  The penalty starts ``delay_s`` seconds after the kick contact, so the
  follow-through of the kick is free and the robot must be at rest from
  ``delay_s`` on. ``window_s`` must equal the ``window_s`` of
  ``kick_contact_cycle`` (the timer starts at that length).
  """
  robot: Entity = env.scene[anchor_cfg.name]
  vel_xy = robot.data.body_link_lin_vel_w[:, anchor_cfg.body_ids[0], :2]
  speed_sq = torch.sum(vel_xy * vel_xy, dim=-1)
  timer = getattr(env, timer_attr, None)
  if timer is None:
    return torch.zeros_like(speed_sq)
  window_steps = max(1, round(window_s / env.step_dt))
  delay_steps = round(delay_s / env.step_dt)
  elapsed = window_steps - timer  # steps since the kick contact
  active = (timer > 0) & (elapsed >= delay_steps)
  return torch.where(active, speed_sq, torch.zeros_like(speed_sq))


# Target speed at kick intensity 0 (m/s): the weakest kick.
KICK_MIN_TARGET_SPEED = 1.0
# Target speed at kick intensity 0.5 (m/s).
KICK_REFERENCE_SPEED = 4.0
# From this target speed on, a kick counts as "as hard as possible": a ball that
# is faster than the target is not wrong (see kick_impact_reward).
KICK_MAX_TARGET_SPEED = 5.0


def kick_intensity_to_target_speed(intensity: torch.Tensor) -> torch.Tensor:
  """Map a per-life commanded kick intensity in [0, 1] (``env.kick_intensity``,
  see ``kick_contact_cycle``/``_place_ball_near_robot``, mdp/events.py) to a
  target ball speed in m/s.

  - 0 to 0.5: geometric (log-uniform) from ``KICK_MIN_TARGET_SPEED`` (1 m/s) to ``KICK_REFERENCE_SPEED`` (4 m/s).
  - 0.5 to 1: ``2 / (1 - intensity)``, from 4 m/s to +inf ("as hard as
    possible"). This is the old curve, so it joins without a step at 0.5.

  At ``intensity = 1`` the second branch divides by zero. Torch gives +inf for a
  float tensor, and every consumer handles +inf (no NaN, no artificial cap).
  """
  slow = KICK_MIN_TARGET_SPEED * (KICK_REFERENCE_SPEED / KICK_MIN_TARGET_SPEED) ** (
    2.0 * intensity
  )
  fast = 2.0 / (1.0 - intensity)
  return torch.where(intensity <= 0.5, slow, fast)


def target_speed_to_kick_intensity(speed: float) -> float:
  """Inverse of ``kick_intensity_to_target_speed`` for one speed (m/s)."""
  if speed <= KICK_MIN_TARGET_SPEED:
    return 0.0
  if speed <= KICK_REFERENCE_SPEED:
    return 0.5 * math.log(speed / KICK_MIN_TARGET_SPEED) / math.log(KICK_REFERENCE_SPEED / KICK_MIN_TARGET_SPEED)
  return 1.0 - 2.0 / speed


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


def _kick_speed_factor(
  speed: torch.Tensor, target_speed: torch.Tensor, sigma: float
) -> torch.Tensor:
  """Signed speed quality in [-1, 1], like ``_kick_dir_factor``: +1 at the
  target speed, 0 at the tolerance boundary, -1 far away. The error is the log
  of the speed ratio, so "too fast by a factor 2" and "too slow by a factor 2"
  count the same, and the tolerance is relative (the same relative width for a
  weak kick of 1 m/s and a kick of 4 m/s). ``sigma`` is in log units; the factor
  is 0 at 1.18 * sigma (sigma 0.25: a speed 34 % off the target).

  From ``KICK_MAX_TARGET_SPEED`` on, the target means "this fast or faster":
  a faster ball is not an error.
  """
  one_sided = target_speed >= KICK_MAX_TARGET_SPEED
  target = torch.clamp(target_speed, max=KICK_MAX_TARGET_SPEED)
  err = torch.log(torch.clamp(speed, min=1e-3) / target)
  err = torch.where(one_sided, torch.clamp(err, max=0.0), err)
  return (torch.exp(-0.5 * torch.square(err / sigma)) - 0.5) * 2.0


def kick_impact_reward(
  env: ManagerBasedRlEnv,
  ball_cfg: SceneEntityCfg,
  dir_sigma: float = 0.5,
  speed_sigma: float = 0.7,
  strictness: float = 1.0,
  near_scale: float = 1.8,
  far_scale: float = 0.7,
) -> torch.Tensor:
  """Reward for the quality of a kick during the post-contact window
  (``env.kick_timer`` > 0), for the speed AND the direction of the ball.

  The reward is ``style * quality``. ``style`` in [0, 1] is the foot
  alignment at the moment of contact (``env.kick_style``). ``quality`` is built
  from two signed factors, both +1 at the optimum, 0 at the tolerance boundary
  and -1 far away:

  - the speed factor (``_kick_speed_factor``): the ball speed against the
    target speed of the commanded intensity
    (``kick_intensity_to_target_speed``). Too slow and too fast are both
    negative. The optimum gives the same reward at every intensity.
  - the direction factor (``_kick_dir_factor``): the ball direction against
    ``env.kick_dir_world``.

  The factors are multiplied. If one of them is negative, the result is
  negative or zero too (``-|speed * dir|``), so two bad factors do not give a
  positive product.

  The speed is the PEAK ball speed since the contact (``env.kick_peak_speed``),
  not the present speed: the ball slows down by rolling friction during the
  window, and the kick is what the foot gave it at the start.

  ``strictness`` in [0, 1] (curriculum) blends a lenient reward with the
  signed quality above. At 0, every kick with the correct foot gives a
  positive reward (0.3 for a bad kick, 1.0 for a perfect kick), so the robot
  finds kicks at all. At 1, the signed quality is used unchanged.

  The reward is scaled by the target speed: ``near_scale`` for the weakest
  kick (1 m/s) and ``far_scale`` for the hardest (``KICK_MAX_TARGET_SPEED``),
  log-linear in between. Near kicks pay more, far kicks less. The mean over the
  intensities is about 1.

  ``dir_sigma`` and ``speed_sigma`` are meant to be narrowed over training with
  ``anneal_reward_param_linear`` (mdp/curriculums.py): wide at first, so that
  the robot finds kicks at all, then narrow, for an exact speed and direction.

  The window, the style and the foot flag (``env.kick_foot_correct``) are
  owned by the ``kick_contact_cycle`` event (mdp/events.py). A kick with the
  wrong foot gets no reward from this term.
  """
  ball: Entity = env.scene[ball_cfg.name]
  timer = getattr(env, "kick_timer", None)
  ball_vel_xy = ball.data.root_link_lin_vel_w[:, :2]
  ball_speed = torch.norm(ball_vel_xy, dim=-1)
  if timer is None:
    return torch.zeros_like(ball_speed)
  active = timer > 0
  foot_correct = getattr(env, "kick_foot_correct", None)
  if foot_correct is not None:
    active = active & foot_correct
  style = getattr(env, "kick_style", None)
  style = torch.ones_like(ball_speed) if style is None else style

  peak = getattr(env, "kick_peak_speed", None)
  if peak is None:
    peak = ball_speed.clone()
  new_contact = getattr(env, "kick_new_contact", None)
  peak = torch.maximum(peak, ball_speed)
  if new_contact is not None:
    peak = torch.where(new_contact, ball_speed, peak)
  env.kick_peak_speed = peak

  intensity = getattr(env, "kick_intensity", None)
  if intensity is None:
    speed_factor = torch.ones_like(ball_speed)
  else:
    speed_factor = _kick_speed_factor(
      peak, kick_intensity_to_target_speed(intensity), speed_sigma
    )
  kick_dir = getattr(env, "kick_dir_world", None)
  dir_factor = (
    torch.ones_like(ball_speed)
    if kick_dir is None
    else _kick_dir_factor(ball_vel_xy, kick_dir, dir_sigma)
  )
  product = speed_factor * dir_factor
  both_ok = (speed_factor >= 0.0) & (dir_factor >= 0.0)
  quality = torch.where(both_ok, product, -torch.abs(product))
  lenient = 0.3 + 0.35 * (quality + 1.0)
  quality = (1.0 - strictness) * lenient + strictness * quality
  if intensity is not None:
    target = torch.clamp(
      kick_intensity_to_target_speed(intensity),
      KICK_MIN_TARGET_SPEED,
      KICK_MAX_TARGET_SPEED,
    )
    u = torch.log(target / KICK_MIN_TARGET_SPEED) / math.log(
      KICK_MAX_TARGET_SPEED / KICK_MIN_TARGET_SPEED
    )
    quality = quality * (near_scale + (far_scale - near_scale) * u)
  return torch.where(active, style * quality, torch.zeros_like(ball_speed))


def kick_height_reward(
  env: ManagerBasedRlEnv,
  ball_cfg: SceneEntityCfg,
  height_scale: float = 0.5,
  dir_sigma: float = 0.5,
) -> torch.Tensor:
  """Reward for the height of the ball during the post-contact window
  (``env.kick_timer`` > 0): ``style * max(dir_factor, 0) * tanh(height /
  height_scale)``, in [0, 1). It is separate from ``kick_impact_reward``, so
  the speed band of that term does not cap how high the ball may fly. A ball
  that goes in the wrong direction (``dir_factor`` < 0) gets 0, not a negative
  value: the direction is already punished by the other terms. ``dir_sigma``
  is narrowed with the same curriculum as the one of ``kick_impact_reward``.
  """
  ball: Entity = env.scene[ball_cfg.name]
  timer = getattr(env, "kick_timer", None)
  ball_vel_xy = ball.data.root_link_lin_vel_w[:, :2]
  ball_height = torch.clamp(ball.data.root_link_pos_w[:, 2] - BALL_RADIUS, min=0.0)
  if timer is None:
    return torch.zeros_like(ball_height)
  active = timer > 0
  foot_correct = getattr(env, "kick_foot_correct", None)
  if foot_correct is not None:
    active = active & foot_correct
  style = getattr(env, "kick_style", None)
  style = torch.ones_like(ball_height) if style is None else style
  kick_dir = getattr(env, "kick_dir_world", None)
  dir_factor = (
    torch.ones_like(ball_height)
    if kick_dir is None
    else torch.clamp(_kick_dir_factor(ball_vel_xy, kick_dir, dir_sigma), min=0.0)
  )
  value = style * dir_factor * torch.tanh(ball_height / height_scale)
  return torch.where(active, value, torch.zeros_like(value))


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
