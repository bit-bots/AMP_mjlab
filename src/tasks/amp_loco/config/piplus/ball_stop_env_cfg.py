"""HighTorque Pi Plus AMP ball-stopping task configuration.

One ball per episode. It lies a few meters in front of the robot while the
robot stands still (idle), is then rolled at the robot with a Gaussian lateral
aim offset, and the robot should stop it. After contact the robot should hold
still; after a 1-2 s hold the episode ends with a success bonus. A ball that
passes, stops short or rolls away ends the episode without a penalty. Phase
logic: ball_stop_cycle / reset_ball_stop (mdp/events.py).

From curriculum stage 2 on, a share of the balls (BALL_IGNORE_PROB) are
"ignore" balls: anywhere in front of the robot, rolled away from it or across,
never toward it or the line through its start pose, and the robot should
just stand (same rewards as in the idle phase). Every ball that comes at the robot from the front is to be stopped.

Built on the flat AMP locomotion env, so the AMP discriminator reward (added
by the AMP runner, see rl_cfg.py) and the base regularization rewards stay in.

Shared with the kick task (kick_env_cfg.py): action clipping to joint limits,
flat turf terrain contact model, the ball entity and its physics randomization,
per-foot ball contact sensors and the noisy, delayed actor ball observation
(here with a std that grows with the ball distance).

Removed from the walk task: the velocity command, its observation, the
velocity-tracking rewards and the command-gated foot slip penalty.
"""

import copy
import dataclasses
import os

import torch

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg

from src.assets.objects import (
  BALL_GEOM_NAME,
  get_ball_cfg,
  get_ball_ghost_cfg,
  get_ball_stop_line_cfg,
)
from src.tasks.amp_loco import mdp as amp_mdp
from src.tasks.amp_loco.config.piplus.env_cfgs import (
  ANCHOR_NAME,
  ROOT_NAME,
  SITE_NAMES,
  piplus_amp_flat_env_cfg,
)
from src.tasks.amp_loco.config.piplus.kick_env_cfg import (
  _BALL_SIZE_MASS_DIST,
  BALL_ENTITY_BODY_NAME,
  BALL_NAME,
  BALL_OBS_MAX_LAG_STEPS,
  BALL_ROLLING_FRICTION_RANGE,
  BALL_SIZE_MASS_SCALE_RANGE,
  BALL_SLIDING_FRICTION_RANGE,
  BALL_TORSIONAL_FRICTION_RANGE,
  LEFT_FOOT_SUBTREE,
  RIGHT_FOOT_SUBTREE,
)
from src.tasks.amp_loco.mdp.terrain import (
  randomize_terrain_contact,
  terrain_collisions,
)

# --- Ball (see reset_ball_stop / ball_stop_cycle, mdp/events.py) ----------
# Spawn distance from the robot base (m).
BALL_SPAWN_DIST_RANGE = (2.0, 4.0)
# Bearing of the spawn point from the robot's heading, +/- deg (0 = straight
# in front), per stage of the ball_aim_std curriculum (via BALL_STAGE_PARAMS):
# the ball comes more and more from the side. It is still aimed at the robot
# (plus the lateral aim offset, perpendicular to its path).
BALL_BEARING_DEG_STAGES = [0.0, 15.0, 30.0, 45.0, 60.0]
# Robot stands still this long (s) before the ball is launched. Was
# (1.0, 3.0); shortened so the ball does not just lie there for long.
BALL_IDLE_TIME_RANGE_S = (0.2, 0.6)
# After the first contact the robot holds this long (s), then success.
BALL_HOLD_TIME_RANGE_S = (1.0, 2.0)
# Ball speed when it reaches the robot (m/s, approximate).
BALL_ARRIVAL_SPEED_RANGE = (0.5, 2.0)
# Lateral aim offset: where the ball's path crosses the line under the robot
# (through its start position, perpendicular to its start heading; see
# aim_on_start_line in ball_stop_cycle). N(0, BALL_AIM_STD) meters, not
# clipped (BALL_AIM_CLIP = None; a float clips to +/- that value).
BALL_AIM_CLIP = None
# Aim sigma curriculum (m): next stage once at least BALL_AIM_PROMOTE_RATE of
# the ended episodes were a success with the ball NOT behind the robot's
# start pose at the end (not more than BALL_BEHIND_TOL behind the line
# through the start position, perpendicular to the start heading; distance
# and speed do not matter). Threshold 0.65. Checked every
# BALL_AIM_EVAL_EPISODES ended episodes (~45 iterations at 4096 envs).
# Stage 3 keeps sigma 0.5 and adds harder balls (BALL_STAGE_PARAMS). Stage 4
# (reached at BALL_STAGE3_PROMOTE_RATE of all stage-3 balls) keeps the aim of
# stage 3 and brings balls from up to 60 deg. "Ignore" balls from stage 2 on.
BALL_AIM_STD_STAGES = [0.25, 0.375, 0.5, 0.5, 0.5]
BALL_AIM_PROMOTE_RATE = 0.65
BALL_AIM_EVAL_EPISODES = 20_000
BALL_AIM_STD = BALL_AIM_STD_STAGES[0]
# "Mixture" aim distribution (default since it clearly beat the Gaussian in
# eval_ball_stop.py; tasks PiPlus-AMP-BallStop and -MixAim, see
# _sample_aim_offset in mdp/events.py): the curriculum widens the bound b
# (m, lateral offset at the robot) instead of a Gaussian sigma. Per ball:
# BALL_AIM_MIX = (uniform in [-b, b], uniform in the newest band
# b_prev <= |offset| <= b, N(0, BALL_AIM_CENTER_STD) clipped to b).
# Promotion counts only the balls of the newest band (BALL_AIM_PROMOTE_ON_BAND).
BALL_AIM_BOUND_STAGES = [0.3, 0.6, 0.9, 1.2, 1.2]
BALL_AIM_MIX = (0.5, 0.3, 0.2)
BALL_AIM_CENTER_STD = 0.1
# Play only, PLAY_AIM_OUTLIERS=1: more balls far from the center, for
# watching a policy. Both tasks then sample the mixture at the bound of
# PLAY_AIM_STAGE (BALL_AIM_BOUND_STAGES), with these weights (full, newest
# band, center): most balls in the band of that stage.
BALL_AIM_PLAY_OUTLIER_MIX = (0.25, 0.65, 0.1)
BALL_AIM_BAND_PROMOTE_RATE = 0.5  # newest band only: harder than the overall rate
BALL_AIM_PROMOTE_ON_BAND = True
# Stage 3 -> 4: all stage-3 balls (not only the newest band) at this rate.
BALL_STAGE3_PROMOTE_RATE = 0.65
# Robustness, per ball (no own rewards, see reset_ball_stop in mdp/events.py):
# - the ball is put back to a new start position (a new ball) at a random
#   time after its launch, before any contact;
# - a second, fake ball appears in the actor observation only (a false
#   detection) somewhere in front of the robot, for a short time.
BALL_RESPAWN_PROB = 0.01
BALL_RESPAWN_DELAY_RANGE_S = (0.0, 2.0)
BALL_DISTRACTOR_PROB = 0.01
BALL_DISTRACTOR_START_RANGE_S = (0.0, 3.0)
BALL_DISTRACTOR_DURATION_RANGE_S = (0.2, 1.0)
BALL_DISTRACTOR_DIST_RANGE = (0.5, 5.0)
BALL_DISTRACTOR_HALF_FOV_DEG = 45.0
# "Ignore" balls (phase BS_IGNORE, see ball_stop_cycle in mdp/events.py):
# from curriculum stage 2 on (BALL_STAGE_PARAMS), a share of the balls lies
# anywhere in front of the robot and rolls away from it or across, never
# toward it or its start line, and the robot should stand still: the idle
# rewards (bs_idle_still, bs_idle_displacement) apply, all ball-stop rewards
# are off, and after BALL_IGNORE_TIME_RANGE_S the episode ends with the
# success bonus. Before the launch they look like any other ball.
# - start: BALL_IGNORE_SPAWN_DIST_RANGE m away, anywhere in front of the
#   robot (bearing uniform in +/- BALL_IGNORE_SPAWN_BEARING_DEG = 90; the
#   camera looks forward);
# - direction: never closer to the robot, never toward the line through its
#   start pose (from either side), see _launch_ignore_balls; with
#   BALL_IGNORE_EDGE_PROB within BALL_IGNORE_EDGE_BAND_DEG of the edges of
#   that cone (across / along the line), else in between (away);
# - launch speed BALL_IGNORE_SPEED_RANGE m/s.
# The critic gets the ignore flag (ball_stop_ignore); the actor has to tell
# from the ball's motion. Not counted for the aim curriculum.
BALL_IGNORE_PROB = 0.03  # from stage 2 on, 0 before
BALL_IGNORE_SPAWN_DIST_RANGE = (0.8, 4.0)
BALL_IGNORE_SPAWN_BEARING_DEG = 90.0  # in front of the robot (camera looks forward)
BALL_IGNORE_EDGE_PROB = 0.5
BALL_IGNORE_EDGE_BAND_DEG = 20.0
BALL_IGNORE_SPEED_RANGE = (0.5, 3.0)
BALL_IGNORE_TIME_RANGE_S = (2.0, 3.5)
# "Ball behind the robot" (curriculum + post-contact ball speed penalty):
# more than this many meters behind the line through the robot's start
# position, perpendicular to its start heading.
BALL_BEHIND_TOL = 0.05
# Post-contact ball speed penalty: sideways speed (across the robot's
# heading) counts this many times, forward/back speed once.
BALL_LAT_SPEED_SCALE = 3.0
# Where the stopped ball should lie: this far (m) in front of the robot base,
# along its heading (bs_end_distance).
BALL_END_FWD_RANGE = (0.15, 0.30)
# Stage 3, sampled per ball (the other balls stay as in stage 2):
# - BALL_FAR_PROB of the balls spawn BALL_FAR_DIST_RANGE m away and arrive
#   with BALL_FAR_ARRIVAL_SPEED_RANGE m/s (faster than normal).
# - BALL_LOFT_PROB of the other balls are launched upward at
#   BALL_LOFT_ANGLE_DEG_RANGE deg with BALL_LOFT_SPEED_SCALE_RANGE times the
#   normal launch speed; they bounce before they roll.
BALL_FAR_PROB = 0.2
BALL_FAR_DIST_RANGE = (4.0, 6.0)
BALL_FAR_ARRIVAL_SPEED_RANGE = (1.5, 3.0)
BALL_LOFT_PROB = 0.15
BALL_LOFT_ANGLE_DEG_RANGE = (10.0, 25.0)
BALL_LOFT_SPEED_SCALE_RANGE = (1.2, 1.5)
BALL_STAGE_PARAMS = {
  0: {"reset_ball": {"spawn_bearing_deg": BALL_BEARING_DEG_STAGES[0]}},
  1: {"reset_ball": {"spawn_bearing_deg": BALL_BEARING_DEG_STAGES[1]}},
  # From stage 2 on (the stage params add up): BALL_IGNORE_PROB "ignore" balls.
  2: {
    "reset_ball": {
      "spawn_bearing_deg": BALL_BEARING_DEG_STAGES[2],
      "ignore_prob": BALL_IGNORE_PROB,
    },
  },
  3: {
    "reset_ball": {"far_prob": BALL_FAR_PROB, "spawn_bearing_deg": BALL_BEARING_DEG_STAGES[3]},
    "ball_stop_cycle": {"loft_prob": BALL_LOFT_PROB},
  },
  # Stage 4: like stage 3 (aim bound 1.2 m, far / lofted balls, ignore
  # balls), balls from up to 60 deg.
  4: {"reset_ball": {"spawn_bearing_deg": BALL_BEARING_DEG_STAGES[4]}},
}
# Ball friction: kick-env ranges (log-uniform), but a share of the balls
# (BALL_LOW_FRICTION_PROB) gets a range BALL_LOW_FRICTION_FACTOR times lower
# instead (log-uniform in [lo / factor, lo]): slides more on the foot and
# rolls further. Applied to sliding and rolling friction. Resampled at
# every reset (was once at startup).
BALL_LOW_FRICTION_PROB = 0.3
BALL_LOW_FRICTION_FACTOR = 3.0
# Actor ball position noise: std = base + per_m * distance (m).
BALL_OBS_STD_BASE = 0.0175  # = kick env std
BALL_OBS_STD_PER_M = 0.02
# The total xy noise is shaped as an ellipse along the line of sight:
# std radial / std tangential (distance is harder to estimate than the
# left/right offset on the real robot). Same total variance as before.
BALL_OBS_RADIAL_TANGENTIAL_RATIO = 2.0

# Reference clips for RSI (reset_from_motion), subfolder of
# src/assets/motions/piplus/amp/. Keep it the same as the AMP discriminator's
# clips (rl_cfg.py, BALL_STOP_AMP_MOTION_SUBDIR), so episodes start from poses
# the discriminator knows.
BALL_STOP_MOTION_SUBDIR = "BallStop2"


def _low_tail_log_uniform_sample(lower, upper, shape, device):
  """Log-uniform in [lower, upper]; with prob BALL_LOW_FRICTION_PROB
  log-uniform in [lower / BALL_LOW_FRICTION_FACTOR, lower] instead."""
  lower = torch.as_tensor(lower, device=device, dtype=torch.float32)
  upper = torch.as_tensor(upper, device=device, dtype=torch.float32)
  u = torch.rand(shape, device=device)
  normal = torch.exp(torch.log(lower) + u * (torch.log(upper) - torch.log(lower)))
  low_lo = lower / BALL_LOW_FRICTION_FACTOR
  low = torch.exp(torch.log(low_lo) + u * (torch.log(lower) - torch.log(low_lo)))
  pick_low = torch.rand(shape, device=device) < BALL_LOW_FRICTION_PROB
  return torch.where(pick_low, low, normal)


_LOW_TAIL_LOG_UNIFORM = dr.Distribution(
  name="low_tail_log_uniform", sample=_low_tail_log_uniform_sample
)


def piplus_amp_ball_stop_env_cfg(
  play: bool = False, aim_dist: str = "mixture"
) -> ManagerBasedRlEnvCfg:
  cfg = piplus_amp_flat_env_cfg(play=play)

  # Clip the policy action to the joint limits (see kick_env_cfg.py).
  _a = cfg.actions["joint_pos"]
  cfg.actions["joint_pos"] = amp_mdp.LimitedJointPositionActionCfg(
    entity_name=_a.entity_name,
    actuator_names=_a.actuator_names,
    scale=_a.scale,
    use_default_offset=_a.use_default_offset,
  )

  # --- Terrain: flat turf, same contact model as the kick task -------------
  cfg.scene.terrain.collisions = terrain_collisions()
  _robot = cfg.scene.entities["robot"]
  _robot.collisions = tuple(
    dataclasses.replace(_c, priority=0) for _c in _robot.collisions
  )
  cfg.events["terrain_contact"] = EventTermCfg(
    func=randomize_terrain_contact,
    mode="startup",
    params={
      "asset_cfg": SceneEntityCfg("terrain"),
      "solref_ranges": {0: (0.006, 0.03), 1: (0.95, 1.05)},
      "solimp_ranges": {0: (0.88, 0.92), 1: (0.94, 0.99), 2: (0.003, 0.01)},
      "shared_random": True,
    },
  )
  del cfg.events["foot_friction"]
  cfg.events["floor_friction"] = EventTermCfg(
    mode="startup",
    func=dr.geom_friction,
    params={
      "asset_cfg": SceneEntityCfg("terrain", geom_names=("terrain",)),
      "operation": "abs",
      "ranges": (0.75, 1.25),
      "shared_random": True,
    },
  )

  # --- Ball entity + physics randomization (same as kick) ------------------
  cfg.scene.entities[BALL_NAME] = get_ball_cfg()
  _ball_geom = SceneEntityCfg(BALL_NAME, geom_names=(BALL_GEOM_NAME,))
  cfg.events["ball_size"] = EventTermCfg(
    mode="startup",
    func=dr.geom_size,
    params={
      "asset_cfg": copy.deepcopy(_ball_geom),
      "operation": "scale",
      "distribution": _BALL_SIZE_MASS_DIST,
      "ranges": BALL_SIZE_MASS_SCALE_RANGE,
      "axes": [0],
    },
  )
  cfg.events["ball_mass"] = EventTermCfg(
    mode="startup",
    func=dr.body_mass,
    params={
      "asset_cfg": SceneEntityCfg(BALL_NAME, body_names=(BALL_ENTITY_BODY_NAME,)),
      "operation": "scale",
      "distribution": _BALL_SIZE_MASS_DIST,
      "ranges": BALL_SIZE_MASS_SCALE_RANGE,
    },
  )
  for _name, _range, _axis, _dist in (
    ("ball_sliding_friction", BALL_SLIDING_FRICTION_RANGE, 0, _LOW_TAIL_LOG_UNIFORM),
    ("ball_torsional_friction", BALL_TORSIONAL_FRICTION_RANGE, 1, "log_uniform"),
    ("ball_rolling_friction", BALL_ROLLING_FRICTION_RANGE, 2, _LOW_TAIL_LOG_UNIFORM),
  ):
    cfg.events[_name] = EventTermCfg(
      mode="reset",
      func=dr.geom_friction,
      params={
        "asset_cfg": copy.deepcopy(_ball_geom),
        "operation": "abs",
        "distribution": _dist,
        "ranges": _range,
        "axes": [_axis],
      },
    )

  # --- Per-foot ball contact sensors (for task rewards) --------------------
  # history_length=4 (= decimation) so a short touch within one control step
  # is not missed (see contact_sensor_touched, mdp/rewards.py).
  def _foot_ball_sensor(name: str, foot: str) -> ContactSensorCfg:
    return ContactSensorCfg(
      name=name,
      primary=ContactMatch(mode="subtree", pattern=foot, entity="robot"),
      secondary=ContactMatch(mode="body", pattern=BALL_ENTITY_BODY_NAME, entity=BALL_NAME),
      fields=("found", "force"),
      reduce="none",
      num_slots=1,
      history_length=4,
    )

  cfg.scene.sensors = (cfg.scene.sensors or ()) + (
    _foot_ball_sensor("r_foot_ball_contact", RIGHT_FOOT_SUBTREE),
    _foot_ball_sensor("l_foot_ball_contact", LEFT_FOOT_SUBTREE),
    # Any robot body touching the ball: drives the contact phase.
    _foot_ball_sensor("robot_ball_contact", ROOT_NAME),
  )

  # --- Observations: drop the velocity command, add the ball ---------------
  cfg.commands.pop("twist", None)
  cfg.curriculum.pop("command_vel", None)
  _anchor = SceneEntityCfg("robot", body_names=(ANCHOR_NAME,))
  for grp_name in ("actor", "critic"):
    grp = cfg.observations[grp_name]
    grp.terms.pop("command", None)
    grp.terms["ball_pos_b"] = ObservationTermCfg(
      func=amp_mdp.object_pos_b,
      params={"object_cfg": SceneEntityCfg(BALL_NAME), "anchor_cfg": copy.deepcopy(_anchor)},
    )
  # Ball velocity: critic only (privileged). The actor infers it from its
  # ball position history (history_length=4).
  cfg.observations["critic"].terms["ball_lin_vel_b"] = ObservationTermCfg(
    func=amp_mdp.object_lin_vel_b,
    params={"object_cfg": SceneEntityCfg(BALL_NAME), "anchor_cfg": copy.deepcopy(_anchor)},
  )
  # Ball-stopping phase + progress: critic only (privileged, the real robot
  # has no phase/timer). See ball_stop_state_obs (mdp/observations.py).
  cfg.observations["critic"].terms["ball_stop_state"] = ObservationTermCfg(
    func=amp_mdp.ball_stop_state_obs,
  )
  # Ball depth behind the start line (m, > 0 behind): critic only, needed to
  # predict bs_behind_shaping (the start pose is not otherwise observed).
  cfg.observations["critic"].terms["ball_behind_depth"] = ObservationTermCfg(
    func=amp_mdp.ball_behind_depth_obs,
    params={"ball_name": BALL_NAME},
  )
  # "Ignore" ball flag: critic only (privileged). Must stay the LAST critic
  # term: scripts/pad_critic_obs.py relies on that to load checkpoints
  # trained without it.
  cfg.observations["critic"].terms["ball_stop_ignore"] = ObservationTermCfg(
    func=amp_mdp.ball_stop_ignore_obs,
  )
  # Actor ball position: noisy and delayed in the world frame, like the kick
  # task, but the isotropic std grows with the ball distance
  # (BALL_OBS_STD_BASE + BALL_OBS_STD_PER_M * r: ~2 cm close like the kick
  # env, ~10 cm at 4 m).
  # The range noise (relative, 1 %) also grows with the distance. No
  # post-kick phase here (no kick_timer), so std_post_kick never applies.
  cfg.observations["actor"].terms["ball_pos_b"] = ObservationTermCfg(
    func=amp_mdp.object_pos_b_noisy_delayed_world,
    params={
      "object_cfg": SceneEntityCfg(BALL_NAME),
      "anchor_cfg": copy.deepcopy(_anchor),
      "std": BALL_OBS_STD_BASE,
      "std_post_kick": BALL_OBS_STD_BASE,
      "std_per_m": BALL_OBS_STD_PER_M,
      "range_noise_std": 0.01,
      "bearing_noise_std_deg": 2.0,
      "radial_tangential_ratio": BALL_OBS_RADIAL_TANGENTIAL_RATIO,
      "max_lag": BALL_OBS_MAX_LAG_STEPS,
    },
  )

  # --- Rewards ------------------------------------------------------------
  # Velocity tracking needs the twist command, which is gone. foot_slip is
  # swapped for the command-free variant.
  for name in ("track_anchor_linear_velocity", "track_anchor_angular_velocity", "foot_slip"):
    cfg.rewards.pop(name, None)
  cfg.rewards["foot_slip"] = RewardTermCfg(
    func=amp_mdp.foot_slip_penalty,
    weight=-0.1,
    params={
      "sensor_name": "feet_ground_contact",
      "asset_cfg": SceneEntityCfg("robot", site_names=SITE_NAMES),
    },
  )
  # Kept from the AMP base env: track_root_height, body_ang_vel_xy_l2,
  # joint_acc_l2, joint_pos_limits, action_rate_l2, self_collisions. The AMP
  # style reward is added by the runner.
  #
  # is_terminated (-200) would also hit the success and missed-ball
  # terminations; only falling is penalized now.
  cfg.rewards["is_terminated"] = RewardTermCfg(
    func=amp_mdp.terminated_by,
    weight=-200.0,
    params={"term_names": ["bad_orientation", "bad_base_height"]},
  )

  # --- Task rewards ----------------------------------------------------------
  # mjlab scales every reward by dt (0.02 s): a per-step term with weight w
  # gives up to w per second, a one-shot term gives w * 0.02 once.
  _ball = SceneEntityCfg(BALL_NAME)
  # Idle (ball not launched yet): stand still, exp(-(|v_xy|^2 + w_z^2)/std^2).
  cfg.rewards["bs_idle_still"] = RewardTermCfg(
    func=amp_mdp.ball_stop_idle_still,
    weight=1.0,
    params={"std": 0.2},
  )
  # Idle: penalty per meter the base moved away from its start point beyond
  # 0.25 m (RSI drift tolerance) -- the robot must wait for the ball, not run
  # to it. -10 per meter and second, e.g. 1 m too far for 2 s costs
  # 0.75 * 10 * 2 = 15, three times the contact bonus.
  cfg.rewards["bs_idle_displacement"] = RewardTermCfg(
    func=amp_mdp.ball_stop_idle_displacement,
    weight=-10.0,
    params={"tolerance": 0.25},
  )
  # Ball incoming: step SIDEWAYS (across the ball's path) toward where the
  # path crosses the robot's start line; moving along the path earns nothing
  # (lateral_only=True). Normalized to [0, 1] (1 at max_speed, or on the path
  # within start_line_tol of the start line). lateral_only=False: original
  # version, toward the closest point on the path in any direction.
  # max_speed 0.7 m/s (was 0.5 with weight 2, then 0.75): far-off balls pay
  # for running faster; weight 3 keeps 2 per second at 0.5 m/s as before.
  cfg.rewards["bs_intercept"] = RewardTermCfg(
    func=amp_mdp.ball_stop_intercept,
    weight=3.0,
    params={
      "max_speed": 0.7,
      "on_line_tol": 0.05,
      "start_line_tol": 0.15,
      "lateral_only": True,
      # Target = crossing of the ball path with the start line (the aim
      # point of ball_stop_cycle aim_on_start_line), not the foot of the
      # perpendicular from the start position onto the path.
      "target_on_start_line": True,
    },
  )
  # First robot-ball contact: one-shot, 250 * 0.02 = 5.
  cfg.rewards["bs_contact"] = RewardTermCfg(
    func=amp_mdp.ball_stop_contact,
    weight=250.0,
  )
  # First contact with the INSIDE of a foot (either foot): one-shot, up to
  # 100 * 0.02 = 2 on top of bs_contact, times clamp(cos(foot medial axis,
  # foot->ball), 0, 1); 0 for toe/heel/outside or a non-foot contact.
  cfg.rewards["bs_contact_medial"] = RewardTermCfg(
    func=amp_mdp.ball_stop_contact_medial,
    weight=100.0,
    params={
      "ball_cfg": copy.deepcopy(_ball),
      "contact_sensor_name": "robot_ball_contact",
      "foot_sensor_names": ("l_foot_ball_contact", "r_foot_ball_contact"),
      "robot_cfg": SceneEntityCfg(
        "robot", body_names=(LEFT_FOOT_SUBTREE, RIGHT_FOOT_SUBTREE)
      ),
    },
  )
  # The other foot touches the ball too (after the first contact, or both
  # in the same step): one-shot, half of bs_contact + bs_contact_medial,
  # 125 * 0.02 * (1 + 0.4 * medial alignment of that foot) = 2.5 .. 3.5.
  cfg.rewards["bs_second_foot_contact"] = RewardTermCfg(
    func=amp_mdp.ball_stop_second_foot_contact,
    weight=cfg.rewards["bs_contact"].weight / 2,
    params={
      "ball_cfg": copy.deepcopy(_ball),
      "contact_sensor_name": "robot_ball_contact",
      "foot_sensor_names": ("l_foot_ball_contact", "r_foot_ball_contact"),
      "robot_cfg": SceneEntityCfg(
        "robot", body_names=(LEFT_FOOT_SUBTREE, RIGHT_FOOT_SUBTREE)
      ),
      "medial_ratio": cfg.rewards["bs_contact_medial"].weight
      / cfg.rewards["bs_contact"].weight,
    },
  )
  # After contact: ball still rolling (m/s). -2 per m/s and second.
  # Sideways (across the robot's current heading) counts BALL_LAT_SPEED_SCALE
  # times: a ball that keeps rolling should rather roll forward than to the
  # side. No extra factor behind the robot any more (behind_scale 1, was a
  # binary x2): "behind" is handled by bs_behind_shaping below.
  # follow_fwd: the forward part is relative to the robot right after the
  # contact (it may walk after a ball rolling ahead) and absolute again at the
  # end of the hold time: v_fwd_ball - (1 - s) * v_fwd_robot, s = hold
  # progress. Sideways stays absolute.
  cfg.rewards["bs_post_contact_ball_speed"] = RewardTermCfg(
    func=amp_mdp.ball_stop_post_contact_ball_speed,
    weight=-2.0,
    params={
      "ball_cfg": copy.deepcopy(_ball),
      "behind_scale": 1.0,
      "behind_tol": BALL_BEHIND_TOL,
      "lat_scale": BALL_LAT_SPEED_SCALE,
      "follow_fwd": True,
    },
  )
  # After contact: ball BALL_END_FWD_RANGE in front of the robot (along its
  # heading), most at the end of the hold time (times the hold progress s).
  # Closer than the range is still fine (std 15 cm), farther costs more
  # (std 10 cm). Up to 4 per second at the end, ~3 over a 1.5 s hold.
  cfg.rewards["bs_end_distance"] = RewardTermCfg(
    func=amp_mdp.ball_stop_end_distance,
    weight=4.0,
    params={
      "ball_cfg": copy.deepcopy(_ball),
      "fwd_range": BALL_END_FWD_RANGE,
      "std_below": 0.15,
      "std_above": 0.10,
    },
  )
  # Ball behind the start line: potential-based shaping, Phi = -f(d),
  # f = tanh(softplus_2cm(d - tol) / 0.2 m) (smooth, saturates ~20 cm behind
  # the line). Positive when the ball comes forward, negative when it rolls
  # back; per episode it sums to ~ -4 * f(d at the end) (the end potential
  # counts), so a ball fully behind costs ~4 (success bonus: 5).
  cfg.rewards["bs_behind_shaping"] = RewardTermCfg(
    func=amp_mdp.ball_stop_behind_shaping,
    weight=4.0,
    params={
      "ball_cfg": copy.deepcopy(_ball),
      "gamma": 0.99,
      "tol": BALL_BEHIND_TOL,
      "soft_width": 0.02,
      "sat_dist": 0.2,
    },
  )
  # After contact: robot base still moving (|v_xy|^2 + w_z^2).
  cfg.rewards["bs_post_contact_robot_motion"] = RewardTermCfg(
    func=amp_mdp.ball_stop_post_contact_robot_motion,
    weight=-2.0,
  )
  # Feet close together (gap between the inner sole edges ~9.3 cm, legs
  # straight down), so the ball does not end up between the legs. Gaussian,
  # std 3 cm, times a gate on the lateral distance of the feet to the ball's
  # line: full within 10 cm, 0 beyond 50 cm (smoothstep), always full after
  # contact. Also in idle (planned line through the start position), so a
  # robot already on the line gets it from the start. <= 1 per second.
  cfg.rewards["bs_feet_closed"] = RewardTermCfg(
    func=amp_mdp.ball_stop_feet_closed,
    weight=1.0,
    params={
      "target_gap": 0.093,
      "std": 0.03,
      "sole_inset": 0.035,
      "gate_full_dist": 0.10,
      "gate_zero_dist": 0.50,
      "robot_cfg": SceneEntityCfg(
        "robot", body_names=("l_ankle_roll_link", "r_ankle_roll_link")
      ),
    },
  )
  # After contact: wide stance, relu(gap - 0.093 m) between the inner sole
  # edges (as bs_feet_closed), linear so there is a gradient also far from
  # closed feet, times the hold progress (0 at the contact, 1 at the end).
  # Gap 0.30 m at the end of the hold time: -0.8 per second.
  cfg.rewards["bs_post_contact_feet_gap"] = RewardTermCfg(
    func=amp_mdp.ball_stop_post_contact_feet_gap,
    weight=-4.0,
    params={
      "target_gap": 0.093,
      "sole_inset": 0.035,
      "ramp": True,
      "robot_cfg": SceneEntityCfg(
        "robot", body_names=("l_ankle_roll_link", "r_ankle_roll_link")
      ),
    },
  )
  # Feet too far apart: relu(d - 0.42 m), d = horizontal ankle distance,
  # linear (the squared version, -10 above 0.45 m, was too weak: ~-0.0005
  # per episode, no effect in eval_ball_stop). AMP reference clips
  # (BallStop2): p50 0.26, p99 0.47, max 0.52; the stage4_cl06 policy
  # reached 0.69 m (wide sideways splits). -2.6 per second at 0.55 m,
  # -4.6 at 0.65 m.
  cfg.rewards["bs_feet_spread"] = RewardTermCfg(
    func=amp_mdp.ball_stop_feet_spread,
    weight=-20.0,
    params={
      "max_dist": 0.42,
      "robot_cfg": SceneEntityCfg(
        "robot", body_names=("l_ankle_roll_link", "r_ankle_roll_link")
      ),
    },
  )
  # Hold time after contact passed: one-shot success bonus, 250 * 0.02 = 5.
  cfg.rewards["bs_success"] = RewardTermCfg(
    func=amp_mdp.ball_stop_success,
    weight=250.0,
  )

  # --- Terminations ------------------------------------------------------------
  # Both are real terminations (no value bootstrapping), not time-outs.
  cfg.terminations["ball_stop_success"] = TerminationTermCfg(
    func=amp_mdp.ball_stop_done_success,
  )
  cfg.terminations["ball_missed"] = TerminationTermCfg(
    func=amp_mdp.ball_stop_done_missed,
  )
  # Idle (<= 3 s) + roll (~2-4 s) + hold (<= 2 s) fits well within this.
  if not play:
    cfg.episode_length_s = 12.0

  # --- Ball: one per episode -------------------------------------------------
  # Must come after reset_from_motion (dict order = event order).
  cfg.events["reset_ball"] = EventTermCfg(
    func=amp_mdp.reset_ball_stop,
    mode="reset",
    params={
      "robot_cfg": SceneEntityCfg("robot"),
      "ball_cfg": copy.deepcopy(_ball),
      "spawn_dist_range": BALL_SPAWN_DIST_RANGE,
      "spawn_bearing_deg": BALL_BEARING_DEG_STAGES[0],  # set by the ball_aim_std curriculum
      "idle_time_range_s": BALL_IDLE_TIME_RANGE_S,
      "hold_time_range_s": BALL_HOLD_TIME_RANGE_S,
      "far_prob": 0.0,  # set by the ball_aim_std curriculum (stage 3)
      "far_dist_range": BALL_FAR_DIST_RANGE,
      "respawn_prob": BALL_RESPAWN_PROB,
      "respawn_delay_range_s": BALL_RESPAWN_DELAY_RANGE_S,
      "distractor_prob": BALL_DISTRACTOR_PROB,
      "distractor_start_range_s": BALL_DISTRACTOR_START_RANGE_S,
      "distractor_duration_range_s": BALL_DISTRACTOR_DURATION_RANGE_S,
      "distractor_dist_range": BALL_DISTRACTOR_DIST_RANGE,
      "distractor_half_fov_deg": BALL_DISTRACTOR_HALF_FOV_DEG,
      "ignore_prob": 0.0,  # set by the ball_aim_std curriculum (stage 2 on)
      "ignore_spawn_dist_range": BALL_IGNORE_SPAWN_DIST_RANGE,
      "ignore_spawn_bearing_deg": BALL_IGNORE_SPAWN_BEARING_DEG,
    },
  )
  cfg.events["ball_stop_cycle"] = EventTermCfg(
    func=amp_mdp.ball_stop_cycle,
    mode="step",
    params={
      "robot_cfg": SceneEntityCfg("robot"),
      "ball_cfg": copy.deepcopy(_ball),
      "contact_sensor_name": "robot_ball_contact",
      "aim_std": BALL_AIM_STD,
      "aim_clip": BALL_AIM_CLIP,
      "aim_dist": aim_dist,
      # The aim offset is where the ball crosses the line under the robot
      # (through its start position, perpendicular to its start heading):
      # every ball crosses it within the aim bound (<= 1.2 m) of the base,
      # from any bearing (was: offset perpendicular to the ball's line of
      # sight, so steep balls crossed up to 1.2 / cos(bearing) m away).
      "aim_on_start_line": True,
      "aim_bound": BALL_AIM_BOUND_STAGES[0],
      "aim_bound_prev": 0.0,
      "aim_mix": BALL_AIM_MIX,
      "aim_center_std": BALL_AIM_CENTER_STD,
      "arrival_speed_range": BALL_ARRIVAL_SPEED_RANGE,
      "far_arrival_speed_range": BALL_FAR_ARRIVAL_SPEED_RANGE,
      "loft_prob": 0.0,  # set by the ball_aim_std curriculum (stage 3)
      "loft_angle_deg_range": BALL_LOFT_ANGLE_DEG_RANGE,
      "loft_speed_scale_range": BALL_LOFT_SPEED_SCALE_RANGE,
      # Ball farther than this from the robot while incoming = miss; above
      # the far spawn distance.
      "miss_max_dist": 8.0,
      "ignore_edge_prob": BALL_IGNORE_EDGE_PROB,
      "ignore_edge_band_deg": BALL_IGNORE_EDGE_BAND_DEG,
      "ignore_speed_range": BALL_IGNORE_SPEED_RANGE,
      "ignore_time_range_s": BALL_IGNORE_TIME_RANGE_S,
    },
  )

  # --- Curriculum: aim sigma, promoted by "ball stopped in front" rate -------
  cfg.curriculum["ball_aim_std"] = CurriculumTermCfg(
    func=amp_mdp.ball_stop_aim_curriculum,
    params={
      "event_name": "ball_stop_cycle",
      "stages": BALL_AIM_STD_STAGES,
      "promote_rate": BALL_AIM_PROMOTE_RATE,
      "eval_episodes": BALL_AIM_EVAL_EPISODES,
      "ball_name": BALL_NAME,
      "start_stage": 0,
      "behind_tol": BALL_BEHIND_TOL,
      "stage_params": BALL_STAGE_PARAMS,
    },
  )
  if aim_dist == "mixture":
    cfg.curriculum["ball_aim_std"].params.update({
      "stages": BALL_AIM_BOUND_STAGES,
      "stage_param": "aim_bound",
      "prev_stage_param": "aim_bound_prev",
      "promote_on_band": BALL_AIM_PROMOTE_ON_BAND,
      "promote_rate": BALL_AIM_BAND_PROMOTE_RATE,
      "stage_promote": {
        3: {"promote_rate": BALL_STAGE3_PROMOTE_RATE, "promote_on_band": False},
      },
    })
  elif aim_dist != "gaussian":
    raise ValueError(f"aim_dist must be 'gaussian' or 'mixture', got {aim_dist!r}")

  # --- RSI reference clips ---------------------------------------------------
  _motion_dir = os.path.abspath(
    os.path.join(
      os.path.dirname(__file__), "..", "..", "..", "..",
      "assets", "motions", "piplus", "amp", BALL_STOP_MOTION_SUBDIR,
    )
  )
  cfg.events["init_motion_loader"].params["motion_dir"] = _motion_dir
  cfg.events["init_motion_loader"].params["recovery_dir"] = _motion_dir
  cfg.events["reset_from_motion"].params["motion_dir"] = _motion_dir

  if play:
    # PLAY_AIM_STAGE=<n> starts the aim sigma curriculum at stage n (the
    # stage is not saved in the checkpoint, so play always starts at 0).
    _stage = min(int(os.environ.get("PLAY_AIM_STAGE", "0")), len(BALL_AIM_STD_STAGES) - 1)
    cfg.curriculum["ball_aim_std"].params["start_stage"] = _stage
    cfg.events["ball_stop_cycle"].params["aim_std"] = BALL_AIM_STD_STAGES[_stage]
    cfg.events["ball_stop_cycle"].params["aim_bound"] = BALL_AIM_BOUND_STAGES[_stage]
    cfg.events["ball_stop_cycle"].params["aim_bound_prev"] = max(
      [b for b in BALL_AIM_BOUND_STAGES[:_stage] if b < BALL_AIM_BOUND_STAGES[_stage]],
      default=0.0,
    )
    # PLAY_AIM_OUTLIERS=1: mixture with most balls in the newest band of the
    # stage (see BALL_AIM_PLAY_OUTLIER_MIX), also for the Gaussian task. The
    # curriculum would write the stage's bound back into the params, so it
    # gets the bound stages and the outlier mix stays.
    if os.environ.get("PLAY_AIM_OUTLIERS", "0") not in ("", "0"):
      cfg.events["ball_stop_cycle"].params["aim_dist"] = "mixture"
      cfg.events["ball_stop_cycle"].params["aim_mix"] = BALL_AIM_PLAY_OUTLIER_MIX
      cfg.curriculum["ball_aim_std"].params.update({
        "stages": BALL_AIM_BOUND_STAGES,
        "stage_param": "aim_bound",
        "prev_stage_param": "aim_bound_prev",
      })
    # Extra params of the stage (far / lofted balls) from the first ball on,
    # not only after the first curriculum call.
    for _st in sorted(BALL_STAGE_PARAMS):
      if _st <= _stage:
        for _event, _params in BALL_STAGE_PARAMS[_st].items():
          cfg.events[_event].params.update(_params)
    # Ghost ball at the position the actor observes (noise + delay).
    cfg.scene.entities["ball_ghost"] = get_ball_ghost_cfg()
    cfg.events["ball_obs_ghost"] = EventTermCfg(
      func=amp_mdp.update_ball_obs_ghost,
      mode="step",
      params={
        "ghost_cfg": SceneEntityCfg("ball_ghost"),
        "anchor_cfg": copy.deepcopy(_anchor),
      },
    )
    # Red line on the ground: a ball stopped behind it is not a success
    # (BALL_BEHIND_TOL behind the start pose, see ball_behind_start).
    cfg.scene.entities["ball_stop_line"] = get_ball_stop_line_cfg()
    cfg.events["ball_stop_line"] = EventTermCfg(
      func=amp_mdp.update_ball_stop_line,
      mode="step",
      params={
        "line_cfg": SceneEntityCfg("ball_stop_line"),
        "tol": BALL_BEHIND_TOL,
      },
    )
    # Resample startup DR on every reset (few envs in play).
    for _ev in cfg.events.values():
      if _ev.mode == "startup" and (
        "mdp.dr" in getattr(_ev.func, "__module__", "")
        or _ev.func is randomize_terrain_contact
        or _ev.func is amp_mdp.randomize_leg_actuators
        or _ev.func is amp_mdp.randomize_gyro_bias
      ):
        _ev.mode = "reset"

  return cfg
