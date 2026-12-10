from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor

from mjlab.utils.lab_api.math import (
  matrix_from_quat,
  subtract_frame_transforms,
  quat_apply,
  quat_apply_inverse,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def _apply_imu_bias(env: "ManagerBasedRlEnv", vec: torch.Tensor) -> torch.Tensor:
  """Left-multiply a (num_envs, 3) body-frame vector by the per-env IMU mounting
  rotation set by ``randomize_imu_mounting_bias`` (identity if unset)."""
  R = getattr(env, "imu_bias_rot", None)
  if R is None:
    return vec
  return torch.bmm(R, vec.unsqueeze(-1)).squeeze(-1)


def imu_gyro_biased(env: "ManagerBasedRlEnv", sensor_name: str) -> torch.Tensor:
  """Gyro (base angular velocity) sensor reading with the IMU mounting bias applied.

  The per-environment gyro offset of ``randomize_gyro_bias`` is added too.
  Actor-only variant of ``builtin_sensor``; the clean critic keeps the unbiased
  reading. Additive gyro noise is applied on top by the observation manager.
  """
  sensor = env.scene[sensor_name]
  gyro = _apply_imu_bias(env, sensor.data)
  bias = getattr(env, "gyro_bias", None)
  return gyro if bias is None else gyro + bias


def imu_projected_gravity_biased(
  env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  """Projected-gravity obs with the IMU mounting bias applied (actor-only)."""
  asset: Entity = env.scene[asset_cfg.name]
  return _apply_imu_bias(env, asset.data.projected_gravity_b)


def robot_body_pos_b(
    env: ManagerBasedRlEnv,
    anchor_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=()),
    body_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=()),
) -> torch.Tensor:
    asset: Entity = env.scene[anchor_cfg.name]
    
    anchor_pos_w = asset.data.body_link_pos_w[:, anchor_cfg.body_ids[0]]   # (num_envs, 3)
    anchor_quat_w = asset.data.body_link_quat_w[:, anchor_cfg.body_ids[0]]  # (num_envs, 4)
    
    body_pos_w = asset.data.body_link_pos_w[:, body_cfg.body_ids]     # (num_envs, num_bodies, 3)
    body_quat_w = asset.data.body_link_quat_w[:, body_cfg.body_ids]   # (num_envs, num_bodies, 4)

    num_bodies = body_pos_w.shape[1]
    pos_b, _ = subtract_frame_transforms(
        anchor_pos_w[:, None, :].expand(-1, num_bodies, -1),
        anchor_quat_w[:, None, :].expand(-1, num_bodies, -1),
        body_pos_w,
        body_quat_w,
    )
    return pos_b.reshape(env.num_envs, -1)

def robot_body_ori_b(
    env: ManagerBasedRlEnv,
    anchor_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=()),
    body_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=()),
) -> torch.Tensor:
    asset: Entity = env.scene[anchor_cfg.name]
    
    anchor_pos_w = asset.data.body_link_pos_w[:, anchor_cfg.body_ids[0]]   # (num_envs, 3)
    anchor_quat_w = asset.data.body_link_quat_w[:, anchor_cfg.body_ids[0]]  # (num_envs, 4)
    
    body_pos_w = asset.data.body_link_pos_w[:, body_cfg.body_ids]     # (num_envs, num_bodies, 3)
    body_quat_w = asset.data.body_link_quat_w[:, body_cfg.body_ids]   # (num_envs, num_bodies, 4)

    num_bodies = body_pos_w.shape[1]
    _, ori_b = subtract_frame_transforms(
        anchor_pos_w[:, None, :].expand(-1, num_bodies, -1),
        anchor_quat_w[:, None, :].expand(-1, num_bodies, -1),
        body_pos_w,
        body_quat_w,
    )
    mat = matrix_from_quat(ori_b)
    return mat[..., :2].reshape(mat.shape[0], -1)

def robot_body_lin_vel_b(
    env: ManagerBasedRlEnv,
    anchor_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=()),
    body_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=()),
) -> torch.Tensor:
    asset: Entity = env.scene[anchor_cfg.name]
    
    body_lin_vel_w = asset.data.body_link_lin_vel_w[:, body_cfg.body_ids]   # (num_envs, num_bodies, 3)
    body_quat_w = asset.data.body_link_quat_w[:, body_cfg.body_ids]       # (num_envs, num_bodies, 4)

    num_bodies = body_lin_vel_w.shape[1]

    body_lin_vel_b = quat_apply_inverse(
        body_quat_w.reshape(-1, 4),
        body_lin_vel_w.reshape(-1, 3),
    ).reshape(env.num_envs, num_bodies, 3)

    return body_lin_vel_b.reshape(env.num_envs, -1)

# Ball observation limits. A kicked ball with low rolling friction can roll tens
# of meters (and fast) within one episode; the unbounded values then reach the
# actor/critic and their observation normalization as huge inputs, which
# produced giant actions (action_rate_l2 spikes) and a policy collapse. Real
# ball positions in this task stay within a few meters.
OBJECT_POS_CLIP_M = 10.0
OBJECT_VEL_CLIP_MS = 15.0


def object_pos_b(
    env: ManagerBasedRlEnv,
    object_cfg: SceneEntityCfg,
    anchor_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=()),
) -> torch.Tensor:
    """Free-body object's root position relative to the anchor body (e.g. ball in
    torso frame), used in place of a velocity command for goal-directed tasks.
    Clipped to +-OBJECT_POS_CLIP_M per axis."""
    anchor: Entity = env.scene[anchor_cfg.name]
    obj: Entity = env.scene[object_cfg.name]

    anchor_pos_w = anchor.data.body_link_pos_w[:, anchor_cfg.body_ids[0]]
    anchor_quat_w = anchor.data.body_link_quat_w[:, anchor_cfg.body_ids[0]]

    pos_b, _ = subtract_frame_transforms(
        anchor_pos_w, anchor_quat_w, obj.data.root_link_pos_w, obj.data.root_link_quat_w,
    )
    return pos_b.clamp(-OBJECT_POS_CLIP_M, OBJECT_POS_CLIP_M)


def object_pos_b_noisy(
    env: ManagerBasedRlEnv,
    object_cfg: SceneEntityCfg,
    anchor_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=()),
    std: float = 0.07,
    std_post_kick: float = 1.0,
    timer_attr: str = "kick_timer",
    range_noise_std: float = 0.2,
    bearing_noise_std_deg: float = 5.0,
    std_per_m: float = 0.0,
    radial_tangential_ratio: float = 1.0,
) -> torch.Tensor:
    """Actor-only noisy variant of ``object_pos_b``: much noisier during the
    post-kick phase (``timer_attr`` on ``env`` > 0, see ``kick_state_obs``)
    than during the normal approach -- models the real robot's vision losing
    good track of the ball right after a fast kick (motion blur / high ball
    speed), not just a flat perception-noise floor throughout.

    On top of that isotropic Cartesian noise, also applies range/bearing
    noise in the anchor's local xy-plane: the ball's true (x, y) there is
    treated as polar coordinates (range ``r = norm(x, y)``, bearing
    ``theta = atan2(y, x)`` -- the direction FROM the robot TO the ball, not
    ``env.kick_dir_world``, which is the commanded direction to kick it in
    and is unrelated to this noise). ``range_noise_std`` is relative (e.g.
    0.2 = 20% of the current range, so error grows with distance, like a real
    range sensor); ``bearing_noise_std_deg`` is an absolute angular error in
    degrees (like a real bearing/angle-of-view estimate, roughly
    distance-independent). This model is applied to the true position BEFORE
    the isotropic noise below, so the two stack as independent error sources
    rather than one replacing the other.

    Noise is applied here (per-env-conditional std), not via the generic
    ``ObservationTermCfg.noise`` pipeline (a single fixed ``GaussianNoiseCfg``
    can't vary by state); ``ObservationTermCfg.delay_max_lag`` still applies
    downstream as normal.

    ``std_per_m``: the isotropic std grows by this much per meter of true
    horizontal range (``std + std_per_m * r``), so a far ball is noisier
    than a close one. 0 (default) keeps the std flat.

    ``radial_tangential_ratio`` q: shapes the xy noise as an ellipse around
    the robot -> ball direction. The xy error of all sources above (range,
    bearing, isotropic) is split into a radial (along the line of sight) and
    a tangential part, and both are scaled so that the expected total xy
    variance stays the same while std_radial / std_tangential = q (q > 1:
    distance is less certain than left/right, as for the real camera).
    1 (default) keeps the noise as it is. The z noise is not changed.
    """
    pos_b = object_pos_b(env, object_cfg, anchor_cfg)

    xy = pos_b[:, :2]
    r = torch.norm(xy, dim=-1)
    theta = torch.atan2(xy[:, 1], xy[:, 0])
    bearing_std = math.radians(bearing_noise_std_deg)
    r_noisy = r * (1.0 + torch.randn_like(r) * range_noise_std)
    theta_noisy = theta + torch.randn_like(theta) * bearing_std
    xy_noisy = torch.stack(
        [r_noisy * torch.cos(theta_noisy), r_noisy * torch.sin(theta_noisy)], dim=-1
    )

    timer = getattr(env, timer_attr, None)
    if timer is None:
        post_kick = torch.zeros(pos_b.shape[0], dtype=torch.bool, device=pos_b.device)
    else:
        post_kick = timer > 0
    sigma = torch.where(
        post_kick,
        torch.full_like(pos_b[:, 0], std_post_kick),
        torch.full_like(pos_b[:, 0], std),
    )
    sigma = sigma + std_per_m * r
    noise = torch.randn_like(pos_b) * sigma.unsqueeze(-1)
    err_xy = xy_noisy - xy + noise[:, :2]

    if radial_tangential_ratio != 1.0:
        # Unit vectors along / across the line of sight.
        e_r = torch.stack([torch.cos(theta), torch.sin(theta)], dim=-1)
        e_t = torch.stack([-torch.sin(theta), torch.cos(theta)], dim=-1)
        err_r = (err_xy * e_r).sum(-1)
        err_t = (err_xy * e_t).sum(-1)
        # Expected variances of the two parts (small-angle bearing error).
        var_r = sigma.square() + (r * range_noise_std).square()
        var_t = sigma.square() + (r * bearing_std).square()
        total = var_r + var_t
        q2 = radial_tangential_ratio**2
        scale_r = torch.sqrt(total * q2 / (1.0 + q2) / var_r.clamp(min=1e-12))
        scale_t = torch.sqrt(total / (1.0 + q2) / var_t.clamp(min=1e-12))
        err_xy = (err_r * scale_r).unsqueeze(-1) * e_r + (err_t * scale_t).unsqueeze(-1) * e_t

    return torch.cat([xy + err_xy, pos_b[:, 2:] + noise[:, 2:]], dim=-1)


def object_pos_b_noisy_delayed_world(
    env: ManagerBasedRlEnv,
    object_cfg: SceneEntityCfg,
    anchor_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=()),
    max_lag: int = 5,
    **noise_kwargs,
) -> torch.Tensor:
    """Actor-only ball position: noisy (``object_pos_b_noisy``), delayed in the
    WORLD frame, and then expressed in the CURRENT anchor frame.

    Each step the noisy measurement is moved to the world frame with the anchor
    pose of that step and stored. The observation is the stored world position
    from ``lag`` steps ago, ``lag`` drawn per env and per step from
    ``0..max_lag``, expressed with the anchor pose of now. A delay in the
    anchor frame would instead drag the ball with the old robot pose, so a
    turning robot would see a ball that is not where it really was. The
    delayed world position is kept in ``env.ball_obs_delayed_w`` (viewer ghost).
    The history is refilled with the current measurement after a reset.

    Distractor (``env.bs_distractor_*``, ball stop only): in its time window
    the measurement is replaced by a second, fake ball. Actor only; the
    critic and the rewards use the real ball.
    """
    anchor: Entity = env.scene[anchor_cfg.name]
    anchor_pos_w = anchor.data.body_link_pos_w[:, anchor_cfg.body_ids[0]]
    anchor_quat_w = anchor.data.body_link_quat_w[:, anchor_cfg.body_ids[0]]

    pos_b = object_pos_b_noisy(env, object_cfg, anchor_cfg, **noise_kwargs)
    pos_w = anchor_pos_w + quat_apply(anchor_quat_w, pos_b)

    # Distractor ball (ball stop, see reset_ball_stop): while active, the
    # measurement is the distractor position with the same noise as the ball.
    start = getattr(env, "bs_distractor_start", None)
    if start is not None:
        step = env.episode_length_buf
        active = (start >= 0) & (step >= start) & (step < env.bs_distractor_end)
        if active.any():
            true_w = env.scene[object_cfg.name].data.root_link_pos_w
            fake_w = env.bs_distractor_pos_w + (pos_w - true_w)
            pos_w = torch.where(active.unsqueeze(-1), fake_w, pos_w)

    hist = getattr(env, "_ball_obs_hist_w", None)
    if hist is None:
        hist = pos_w.unsqueeze(1).repeat(1, max_lag + 1, 1)
    hist = torch.roll(hist, shifts=1, dims=1)  # index k = k steps ago
    hist[:, 0] = pos_w
    fresh = env.episode_length_buf == 0
    if fresh.any():
        hist[fresh] = pos_w[fresh].unsqueeze(1)
    env._ball_obs_hist_w = hist

    lag = torch.randint(0, max_lag + 1, (pos_w.shape[0],), device=pos_w.device)
    delayed_w = hist[torch.arange(pos_w.shape[0], device=pos_w.device), lag]
    env.ball_obs_delayed_w = delayed_w
    return quat_apply_inverse(anchor_quat_w, delayed_w - anchor_pos_w)


def object_lin_vel_b(
    env: ManagerBasedRlEnv,
    object_cfg: SceneEntityCfg,
    anchor_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=()),
) -> torch.Tensor:
    """Free-body object's linear velocity expressed in the anchor body's frame.
    Clipped to +-OBJECT_VEL_CLIP_MS per axis."""
    anchor: Entity = env.scene[anchor_cfg.name]
    obj: Entity = env.scene[object_cfg.name]

    anchor_quat_w = anchor.data.body_link_quat_w[:, anchor_cfg.body_ids[0]]
    vel_b = quat_apply_inverse(anchor_quat_w, obj.data.root_link_lin_vel_w)
    return vel_b.clamp(-OBJECT_VEL_CLIP_MS, OBJECT_VEL_CLIP_MS)


def kick_dir_heading_b(
    env: ManagerBasedRlEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Target kick direction (``env.kick_dir_world``, a world-frame unit
    vector in the ground plane -- see ``kick_contact_cycle``, mdp/events.py)
    rotated into the robot base link's yaw frame: a 2D vector ``(x, y)``
    where +x is the base's current forward heading and +y is 90deg to its
    left. Yaw-only (not the base's full 3D orientation), since both the
    target direction and this representation live entirely in the ground
    plane.

    Without this, the policy has no way to know which direction is
    currently being asked for -- ``kick_direction_reward``/
    ``kick_impact_reward`` score against ``kick_dir_world``, but nothing
    exposed it as an observation.
    """
    robot: Entity = env.scene[robot_cfg.name]
    kick_dir = getattr(env, "kick_dir_world", None)
    if kick_dir is None:
        return torch.zeros(env.num_envs, 2, device=env.device)
    kick_dir = kick_dir / (torch.norm(kick_dir, dim=-1, keepdim=True) + 1e-6)
    yaw = robot.data.heading_w
    cos_yaw, sin_yaw = torch.cos(yaw), torch.sin(yaw)
    x_b = cos_yaw * kick_dir[:, 0] + sin_yaw * kick_dir[:, 1]
    y_b = -sin_yaw * kick_dir[:, 0] + cos_yaw * kick_dir[:, 1]
    return torch.stack([x_b, y_b], dim=-1)


def kick_dir_heading_b_noisy(
    env: ManagerBasedRlEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    std_rad: float = 0.0873,  # ~5deg
) -> torch.Tensor:
    """Actor-only noisy variant of ``kick_dir_heading_b``: Gaussian noise
    added directly to the underlying yaw ANGLE, not the raw (x, y)
    components -- component-wise additive noise on a unit vector (mjlab's
    generic ``GaussianNoiseCfg`` pipeline, used for e.g. ``ball_pos_b``)
    would corrupt the unit-norm representation, whereas perturbing the angle
    and re-encoding as ``(cos, sin)`` models a noisy heading sensor while
    keeping the output a proper unit vector regardless of noise magnitude.

    Resampled every step (like mjlab's other per-step observation noise),
    not a fixed per-episode bias.
    """
    robot: Entity = env.scene[robot_cfg.name]
    kick_dir = getattr(env, "kick_dir_world", None)
    if kick_dir is None:
        return torch.zeros(env.num_envs, 2, device=env.device)
    angle_w = torch.atan2(kick_dir[:, 1], kick_dir[:, 0])
    angle_b = angle_w - robot.data.heading_w
    angle_b = angle_b + torch.randn_like(angle_b) * std_rad
    return torch.stack([torch.cos(angle_b), torch.sin(angle_b)], dim=-1)


def kick_state_obs(
    env: ManagerBasedRlEnv, timer_attr: str = "kick_timer"
) -> torch.Tensor:
    """One-hot encoding of the kick_contact_cycle two-phase state
    (mdp/events.py) -- ``[kicking, post_kick]``:

    - kicking: the ball hasn't been struck yet in its current "life"
      (``kick_timer`` == 0); the robot may strike it at any time.
    - post_kick: reward-farming window after a kick, purely timer-driven
      (``kick_timer`` > 0).

    Lets the policy directly condition behavior (e.g. approach/strike vs
    hold-through) on which phase it's in, instead of having to infer it
    implicitly from the ball's position/its own state.
    """
    timer = getattr(env, timer_attr, None)
    if timer is None:
        return torch.zeros(env.num_envs, 2, device=env.device)
    post_kick = timer > 0
    kicking = ~post_kick
    return torch.stack([kicking, post_kick], dim=-1).float()


def kick_intensity_obs(
    env: ManagerBasedRlEnv, intensity_attr: str = "kick_intensity"
) -> torch.Tensor:
    """Commanded kick intensity for the current ball "life" (``env.kick_intensity``,
    set by ``kick_contact_cycle``/``_place_ball_near_robot``, mdp/events.py):
    a continuous value in [0, 1], nonlinearly mapped to a target ball speed
    by ``kick_intensity_to_target_speed`` (mdp/rewards.py) -- 0.0 -> 1 m/s,
    0.5 -> 4 m/s, 1.0 -> unbounded ("as hard as possible").

    This is a task command, not a sensed quantity -- the actor must see the
    exact value it is being asked to act on. It goes to both the actor and
    critic groups with no noise, the same as a real commanded input would be.
    ``kick_speed_cap_penalty`` (mdp/rewards.py) reads the same attribute to
    penalize a trial where the ball ends up faster than its target speed.
    """
    intensity = getattr(env, intensity_attr, None)
    if intensity is None:
        return torch.zeros(env.num_envs, 1, device=env.device)
    return intensity.float().unsqueeze(-1)


def robot_body_ang_vel_b(
    env: ManagerBasedRlEnv,
    anchor_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=()),
    body_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=()),
) -> torch.Tensor:
    asset: Entity = env.scene[anchor_cfg.name]
    
    body_ang_vel_w = asset.data.body_link_ang_vel_w[:, body_cfg.body_ids]   # (num_envs, num_bodies, 3)
    body_quat_w = asset.data.body_link_quat_w[:, body_cfg.body_ids]       # (num_envs, num_bodies, 4)

    num_bodies = body_ang_vel_w.shape[1]

    body_ang_vel_b = quat_apply_inverse(
        body_quat_w.reshape(-1, 4),
        body_ang_vel_w.reshape(-1, 3),
    ).reshape(env.num_envs, num_bodies, 3)

    return body_ang_vel_b.reshape(env.num_envs, -1)

def ball_behind_depth_obs(env: ManagerBasedRlEnv, ball_name: str = "ball", clip: float = 2.0) -> torch.Tensor:
    """Critic-only: signed distance (m) of the ball behind the line through
    the robot's START pose (> 0 behind), clipped to +-``clip``. Privileged:
    the start pose is needed to predict ball_stop_behind_shaping."""
    if not hasattr(env, "bs_start_xy"):
        return torch.zeros(env.num_envs, 1, device=env.device)
    ball = env.scene[ball_name]
    rel = ball.data.root_link_pos_w[:, :2] - env.bs_start_xy
    d = -(rel * env.bs_start_fwd).sum(-1)
    return d.clamp(-clip, clip).unsqueeze(-1)


def ball_stop_state_obs(
    env: ManagerBasedRlEnv, incoming_horizon_s: float = 4.0
) -> torch.Tensor:
    """Critic-only ball-stopping state (ball_stop_cycle, mdp/events.py):
    ``[idle, incoming, contact, progress]``.

    One-hot phase plus the progress within the phase, in [0, 1]:
    - idle: fraction of the idle time before the launch that has passed,
    - incoming: time since the launch / ``incoming_horizon_s`` (clipped),
    - contact: fraction of the hold time before success that has passed.

    Privileged (asymmetric actor-critic): the real robot has no phase or
    timer, so the actor must not get this. It lets the value function tell
    apart states that look the same but differ in pending reward, e.g. a
    resting ball at the foot after contact (success bonus coming) vs. without
    contact (missed, episode about to end).
    """
    phase = getattr(env, "bs_phase", None)
    if phase is None:
        return torch.zeros(env.num_envs, 4, device=env.device)
    # The ignore phase (BS_IGNORE = 3) shows as "incoming" here, with the
    # fraction of its run time as progress; ball_stop_ignore_obs tells the
    # two apart (kept out of this term so its size stays the same).
    ignore = phase == 3
    onehot = torch.nn.functional.one_hot(phase.clamp(max=2), num_classes=3).float()
    onehot[ignore] = torch.tensor([0.0, 1.0, 0.0], device=env.device)
    steps = env.bs_phase_steps.float()
    idle_prog = env.episode_length_buf.float() / env.bs_launch_step.float().clamp(min=1.0)
    incoming_prog = torch.where(
        ignore,
        steps / env.bs_hold_steps.float().clamp(min=1.0),
        steps * env.step_dt / incoming_horizon_s,
    )
    contact_prog = steps / env.bs_hold_steps.float().clamp(min=1.0)
    progress = torch.stack([idle_prog, incoming_prog, contact_prog], dim=-1)
    progress = (progress * onehot).sum(-1, keepdim=True).clamp(0.0, 1.0)
    return torch.cat([onehot, progress], dim=-1)


def ball_stop_ignore_obs(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Critic-only: 1 if this episode's ball is an "ignore" ball (rolled away
    from the robot or across in front of it, see BS_IGNORE in
    mdp/events.py; the robot should just stand), else 0. Known from the
    reset on, also before the launch. Privileged: the actor has to tell from
    the ball's motion."""
    flag = getattr(env, "bs_ignore", None)
    if flag is None:
        return torch.zeros(env.num_envs, 1, device=env.device)
    return flag.float().unsqueeze(-1)
