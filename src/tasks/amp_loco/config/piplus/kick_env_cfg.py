"""HighTorque Pi Plus AMP soccer-kick task configuration.

Ball model and spawn/respawn geometry are copied from mjxperiment's kick task
(mujoco_playground/_src/locomotion/piplus/kick.py, read but not edited -- see
src/assets/objects/ball.py and the event functions in
src/tasks/amp_loco/mdp/events.py for exact values/logic mirrored from there).

The reward design is deliberately simpler than mjxperiment's: no commanded kick
direction/speed, no kick-ready/style shaping. The AMP discriminator (trained on
the retargeted CMU soccer-kick clips, src/assets/motions/piplus/amp/Kick/) already
supplies a natural kicking-motion prior; the task reward only needs to steer WHERE
and WHEN that motion fires:
  - move toward the ball instead of tracking a velocity command,
  - reward for EITHER foot touching the ball (foot-agnostic -- ball-velocity-
    based, not tied to a specific foot), scaled up by the resulting ball
    speed/height for a few seconds after contact (kick_impact_reward, windowed by
    the kick_contact_cycle event, which also picks whichever foot was actually
    closer to the ball to score contact quality), after which the ball resets
    nearby WITHOUT ending the episode -- the whole ball lifecycle is
    contact-driven, not distance-driven (no penalty/reset for the ball just
    being far away),
  - a penalty when close to the ball if either foot's inside (medial) edge
    isn't facing it, to discourage toe-poke/front-of-foot contact with either
    foot,
  - no termination for kicking with the "wrong" foot -- there isn't one.
  - balls that are shot at the robot (share grows with a curriculum, see
    BALL_SHOT_* below): the robot must deflect or intercept them. A shot ball
    that passes the robot untouched respawns and gives a penalty.
"""

import copy
import math
import dataclasses
import os

import torch

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity.mdp.rewards import feet_air_time

from src.assets.objects import BALL_GEOM_NAME, get_ball_cfg, get_ball_ghost_cfg
from src.tasks.amp_loco import mdp as amp_mdp
from src.tasks.amp_loco.config.piplus.env_cfgs import (
  ANCHOR_NAME,
  ROOT_NAME,
  SITE_NAMES,
  piplus_amp_flat_env_cfg,
)
from src.tasks.amp_loco.mdp.terrain import (
  randomize_terrain_contact,
  terrain_collisions,
)

BALL_NAME = "ball"

# The ball respawns after a kick only if it moved at least this far (m). Small,
# so that a weak kick (the slowest kick intensity, 1 m/s) ends the life too.
KICK_MIN_BALL_TRAVEL = 0.03

# Random ball nudges: interval per env (s) and how far the ball rolls (m).
BALL_PUSH_INTERVAL_S = (0.5, 3.0)
BALL_PUSH_DISTANCE_RANGE = (0.05, 2.0)
# Actor ball delay: 2 to 3 control steps of 0.02 s (40 to 60 ms), drawn per env
# and per step. It is applied to the world-frame ball position (see
# object_pos_b_noisy_delayed_world) and to the kick direction.
BALL_OBS_MIN_LAG_STEPS = 2
BALL_OBS_MAX_LAG_STEPS = 3
# Frozen actor ball observation: probability per step to keep the previous value
# exactly. Each env draws its probability from this range in each episode.
BALL_OBS_FREEZE_PROB_RANGE = (0.02, 0.05)
# The penalty for a foot that does not face the ball stops at this iteration.
FOOT_ALIGNMENT_END_ITERATION = 3_500
# The actor sees only the present step of each term. The GRU of the actor
# (rsl_rl/modules/actor_critic_gru.py) keeps the past. The critic keeps a short
# history for all terms (time-major). The mirror loss reads these numbers.
ACTOR_HISTORY_STEPS = 1
CRITIC_HISTORY_STEPS = 4


def actor_term_history_steps(term_name: str) -> int:
  """History length (control steps) of an actor observation term."""
  del term_name  # all terms have the same length
  return ACTOR_HISTORY_STEPS


def _set_actor_term_history(group: ObservationGroupCfg) -> None:
  """Give each actor term its own history length.

  The mjlab ObservationManager applies a group history_length to all terms of
  the group. Thus the group value must be None. Then each term keeps its own
  history_length and flattens its history (flatten_history_dim=True): the
  values of one term are [step_0, step_1, ...], oldest step first. The group
  concatenates the terms in term order (term-major). history_ordering="term"
  states this layout (mjlab uses the field only with a group history; the
  rollout diagnostics read it).
  """
  group.history_length = None
  group.history_ordering = "term"
  for name, term in list(group.terms.items()):
    if term is None:
      continue
    # A copy: the actor and the critic can share term objects.
    group.terms[name] = dataclasses.replace(
      term, history_length=actor_term_history_steps(name), flatten_history_dim=True
    )
# No pushes before iteration 2000; the push chance then rises linearly to 1
# at iteration 15000.
BALL_PUSH_RAMP_ITERATIONS = (2_000, 15_000)
BALL_ENTITY_BODY_NAME = "ball"  # body name inside the ball's own MJCF (see ball.py)
RIGHT_FOOT_SUBTREE = "r_ankle_roll_link"
LEFT_FOOT_SUBTREE = "l_ankle_roll_link"


def _clamped_gaussian_sample(mean, std, shape, device):
  """Gaussian sample clamped to +/-3 std, so a tail draw can't produce a
  degenerate (non-positive) scale factor for a physical quantity like ball
  radius/mass. Only clips the ~0.3% tail, so the requested std is preserved
  almost exactly everywhere else.

  Deliberately doesn't delegate to mjlab's ``sample_gaussian``: the DR engine
  (``_generate_random_values``, dr/_core.py) always calls distributions with
  ``mean``/``std`` pre-wrapped as shape-``(1,)`` tensors, and
  ``sample_gaussian``'s tensor branch calls ``torch.normal(mean=mean,
  std=std)`` directly -- which returns a tensor shaped like ``mean``/``std``
  (i.e. a single value), silently ignoring ``shape`` entirely. In this DR
  engine that means every env would get the SAME sampled scale factor
  instead of independent ones (confirmed empirically: identical radius/mass
  across all envs). Sampling standard noise at the requested ``shape``
  ourselves and scaling it sidesteps that.
  """
  mean_t = torch.as_tensor(mean, device=device, dtype=torch.float32)
  std_t = torch.as_tensor(std, device=device, dtype=torch.float32)
  samples = mean_t + torch.randn(*shape, device=device) * std_t
  return torch.clamp(samples, min=mean_t - 3 * std_t, max=mean_t + 3 * std_t)


# +/-20% std scale factor, reused for both ball radius and mass -- each
# sampled independently (not coupled through a shared density), matching how
# they were requested.
_BALL_SIZE_MASS_DIST = dr.Distribution(
  name="clamped_gaussian", sample=_clamped_gaussian_sample
)
BALL_SIZE_MASS_SCALE_RANGE = (1.0, 0.2)  # (mean, std) scale factor.
# Sliding (tangential) friction: heavy randomization, since foot/ball contact
# behavior during a kick is sensitive to it and we don't have a good prior for
# the right value. log_uniform keeps samples positive and spreads them
# multiplicatively around the nominal 0.6 rather than linearly. Rolling
# (axis 2) already looks right and torsional (axis 1) wasn't flagged, so
# both are left at their fixed nominal values (see BALL_FRICTION, ball.py).
# UPDATE: both are now randomized too, see the ranges below.
BALL_SLIDING_FRICTION_RANGE = (0.1, 1.6)
# Torsional (spin about the contact normal, axis 1) and rolling (axis 2)
# friction, both log_uniform. The units are LENGTHS: the friction torque limit
# is mu * normal force. Measured in MuJoCo for this ball (r=0.07 m, 0.205 kg,
# priority above ground):
#   rolling mu  0.004 / 0.016 / 0.1  -> from 2 m/s rolls 5.5 / 1.7 / 0.6 m
#                                       (mean decel 0.35 / 1.3 / 3.7 m/s^2)
#   torsional mu 0.001 / 0.005 / 0.1 -> spin of 15 rad/s stops in 6 / 0.7 / 0 s
# Rolling lower end raised from 0.004 to 0.01 (6 m -> 2.9 m roll-out from 2 m/s,
# 0.7 m/s^2): at 0.004 a hard kick sent the ball tens of meters away, and the
# huge ball-position observation collapsed training (see OBJECT_POS_CLIP_M in
# observations.py).
# Upper ends are the old fixed nominal (0.1, a dead-stop ball that was judged
# to look right); lower ends are a real ball on a hard floor or short turf.
BALL_ROLLING_FRICTION_RANGE = (0.01, 0.1)
BALL_TORSIONAL_FRICTION_RANGE = (0.001, 0.1)

# Ball spawn/respawn geometry (see _place_ball_near_robot, mdp/events.py): the
# distance comes from BALL_DIST_RANGE, the bearing is uniform around the robot
# (+/- BALL_ANGLE_RANGE_DEG from its heading; 180 = anywhere, also behind it).
BALL_DIST_RANGE = (0.3, 1.0)
BALL_ANGLE_RANGE_DEG = 180.0
# Target kick direction sampled within the robot's heading at spawn time +/-
# this cone. 180 = any direction.
KICK_DIR_CONE_DEG = 180.0
# Approach field for the go-to-ball reward (mdp/rewards.py approach_field,
# same maths as the "Ball Approach Field" web viewer): two mirrored slots
# behind the ball, 5 cm behind and 12 cm to each side of the kick line, inside
# a 30 cm keep-out circle around the ball.
APPROACH_SLOT_BACK = 0.05
APPROACH_SLOT_LATERAL = 0.12
APPROACH_KEEPOUT_RADIUS = 0.30
APPROACH_KEEPOUT_SOFTNESS = 0.15
APPROACH_CIRCLE_FADE = 0.6
APPROACH_LANE_HALF_WIDTH = 0.40
APPROACH_LANE_STRENGTH = 1.0
APPROACH_LANE_BEHIND_GAIN = 0.35
APPROACH_MAX_SPEED = 1.0
# Kick intensity (env.kick_intensity, see kick_contact_cycle) is a continuous
# command in [0, 1], resampled uniformly for every ball "life" and mapped to a
# target ball speed by kick_intensity_to_target_speed (mdp/rewards.py): 0.0 ->
# 1 m/s (the weakest kick), 0.5 -> 4 m/s, 1.0 -> "as hard as
# possible". kick_impact_reward gives the same maximum for the target speed at
# every intensity, and negative values for a ball that is too slow or too fast.
# Post-contact reward-farming window before the ball resets in place (episode
# keeps running). Halved from 2.0s.
KICK_WINDOW_S = 1.0
# The actor sees the ball position as s * tanh(x / s) (bounded by s metres).
BALL_POS_TANH_SCALE_M = 3.0
# Seconds after the kick contact until the post-kick stop penalty starts.
POST_KICK_REST_DELAY_S = 0.5
# A swing shorter than this is penalized at touchdown (after the curriculum).
MIN_SWING_PENALTY_S = 0.3
# Bumped from 0.5 so the foot starts turning to line up the medial edge earlier
# in the approach, not just in the last half-meter.
FOOT_ALIGNMENT_CLOSE_DIST = 0.9
# foot_base_proximity_penalty's minimum allowed foot-to-base_link distance --
# discourages tucked-leg poses instead of genuinely reaching/stepping.
FOOT_BASE_MIN_DIST = 0.3
# move_to_ball/torso_orient_to_ball measure from a point 20cm to the side of
# the anchor (torso) instead of the anchor's own origin -- lines the approach
# up around whichever foot select_kick_foot_is_left currently picks, rather
# than the body center. -Y is the robot's right (matches
# foot_medial_alignment's convention: r_ankle_roll_link sits on the -Y side),
# so a right-foot selection gets a negative offset, a left-foot selection a
# positive one -- recomputed every step from the CURRENT ball position and
# target kick angle, not a fixed side.
KICK_APPROACH_OFFSET_MAGNITUDE = 0.20
# select_kick_foot_is_left's hard decision boundary (mdp/rewards.py): within
# this many degrees of straight ahead, pick the foot on the ball's own side;
# beyond it, pick by kick angle alone (a left-angled kick needs the right
# foot to swing across the body, a right-angled kick needs the left foot).
# Interactively tuned/validated as a hard rule, not a blend -- see the kick
# foot selector debug tool. Shared by the approach offset above,
# kick_contact_cycle's foot-correctness gating, and ball_kick_contact's
# reward/penalty, so all three agree on which foot is "correct" at any
# given moment.
KICK_FOOT_SELECT_ANGLE_THRESHOLD_DEG = 20.0
# kick_direction_reward/kick_impact_reward's angular tolerance (Gaussian
# sigma, radians), narrowed over training via a curriculum -- see
# anneal_reward_param_linear below. Was 45deg -> 5deg over iterations
# 2000-7000, but both rewards are SIGNED (_kick_dir_factor ranges -1 to +1),
# and the log showed kick_impact/kick_direction flipping from clearly
# positive to negative right at iteration 7000 -- exactly when the tolerance
# finished tightening to a very demanding 5deg, before the policy could
# reliably hit it, making kicking net-negative in expectation and collapsing
# the incentive to commit to a full kick. Now a longer runway (2000-14000)
# and a less extreme final tolerance (15deg).
KICK_DIR_SIGMA_START = math.radians(60.0)
KICK_DIR_SIGMA_END = math.radians(15.0)
# Tolerance of the kick speed in log units of the speed ratio (kick_impact,
# _kick_speed_factor). The reward is 0 at 1.18 * sigma: 1.2 is a ball 4.1 times
# too fast or too slow, 0.4 is a ball 60 % off the target speed (x1.6 or /1.6).
KICK_SPEED_SIGMA_START = 1.2
KICK_SPEED_SIGMA_END = 0.4

# --- Balls shot at the robot ------------------------------------------------
# At each ball spawn (episode reset, respawn after a kick or a miss) the ball is
# "shot" at the robot with probability shot_prob, else it is static (as
# before). The robot must deflect or intercept the shot ball. See
# _place_ball_near_robot in mdp/events.py. Ported from the branch
# moving-ball-interception (6fcf003), with these changes: a curriculum for the
# share and the speed, an arrival speed instead of a launch speed, and a
# respawn plus a penalty for a miss instead of a termination. The rewards keep
# the present ball position as the target (no intercept point).
#
# Curriculum: no shot balls up to iteration BALL_SHOT_RAMP_ITERATIONS[0]. Then
# the share rises linearly from BALL_SHOT_PROB_START to BALL_SHOT_PROB_END,
# and the maximum arrival speed rises linearly from
# BALL_SHOT_ARRIVAL_SPEED_MAX_START to BALL_SHOT_ARRIVAL_SPEED_MAX_END, both at
# iteration BALL_SHOT_RAMP_ITERATIONS[1]. The ramp starts after the robot
# learned to go to the static ball and touch it (ball_kick_contact stops at
# iteration 2000), so the first shot balls are few and slow. With the random
# pushes of the static balls, most balls move at the end.
BALL_SHOT_PROB_START = 0.0
BALL_SHOT_PROB_END = 0.75
BALL_SHOT_RAMP_ITERATIONS = (3_000, 13_000)
# Spawn distance (m) and bearing (+/- deg from the robot heading) of a shot
# ball. The bearing is in front of the robot, so that a camera can see the ball.
BALL_SHOT_DIST_RANGE = (2.5, 5.0)
BALL_SHOT_BEARING_DEG = 60.0
# Speed (m/s) of the ball when it arrives at the aim point, uniform in
# [BALL_SHOT_ARRIVAL_SPEED_MIN, max]. The max follows the curriculum above. The
# launch speed comes from the rolling friction model of random_ball_push, so a
# slow ball on a high-friction draw also arrives. The launch speed is capped.
BALL_SHOT_ARRIVAL_SPEED_MIN = 0.5
BALL_SHOT_ARRIVAL_SPEED_MAX_START = 1.0
BALL_SHOT_ARRIVAL_SPEED_MAX_END = 4.0
BALL_SHOT_MAX_LAUNCH_SPEED = 10.0
# A shot ball gets no weak kick command: the target speed is at least this (m/s).
BALL_SHOT_MIN_TARGET_SPEED = 1.5
# A contact with a shot ball is a kick only if the ball is faster than this (m/s)
# when the foot leaves it. Else the robot must touch the ball again.
BALL_SHOT_KICK_MIN_SPEED = 1.0
# Std (m) of the 2D Gaussian aim offset around the robot root position, as in
# 6fcf003.
BALL_SHOT_AIM_STD = 0.4
# A shot ball that is this far (m) past the robot along its shot direction and
# has no foot touch is a miss: it respawns and ball_missed gives a penalty.
BALL_MISS_MARGIN = 1.0
# The penalty value is 1 for one step, the reward manager multiplies by the
# step time (0.02 s): -500 gives -10 per miss. A good kick gives about 10 to
# 40 from kick_impact. Without a penalty, a miss would be free and gives a
# new (possibly static and near) ball, so the robot could learn to let shot
# balls pass.
BALL_MISS_PENALTY_WEIGHT = -500.0

# --- Reward for moving toward the path of a fast shot ball -----------------
# Active only while a shot ball has no foot touch, rolls faster than this
# speed (m/s) and has not yet passed the robot. See intercept_path_reward.
INTERCEPT_MIN_BALL_SPEED = 1.0
# The robot must be more than this distance (m) ahead of the ball along the
# ball velocity. Closer, the ball is at the robot and the direction of the path
# is not stable.
INTERCEPT_MIN_ALONG = 0.3
# The path is a lane of this half width (m). The shot aim has a Gaussian offset
# of BALL_SHOT_AIM_STD around the robot, and a foot reaches about 0.2 m to the
# side. Inside the lane the reward is zero.
INTERCEPT_DEADBAND = 0.2
# The paid speed rises from zero at the edge of the lane to the maximum over
# this distance (m).
INTERCEPT_RAMP = 0.6
# Maximum paid speed (m/s) toward the path. Slightly above APPROACH_MAX_SPEED,
# because a shot ball arrives within 1 to 3 s.
INTERCEPT_MAX_SPEED = 1.5
# The value is a speed in m/s and the reward manager multiplies by the step
# time. A robot that crosses 0.8 m at 1.5 m/s earns about 4 per ball at weight
# 4. A miss costs about 10 (BALL_MISS_PENALTY_WEIGHT).
# History: 4.0 was too weak. In the run with weight 4, the logged value at
# 38 % shot balls was 0.032 (per second of episode time), against -0.178 for
# ball_missed and 9.9 for kick_impact. The policy did not use it. 20.0 makes
# it about as large as the miss penalty at that stage.
# Weight 20 also did not change the misses: up to iteration 8500 the miss
# penalty and the kick values were the same as at weight 4. Weight 100 pays
# 100 per metre moved toward the path, about 10 times a miss (10) for a
# lunge of 1 m. Risk: the reward uses the torso velocity, and a fall costs
# only about 4. Watch the fall share (bad_orientation, bad_base_height).
# Off since the GRU actor: weight 100 gave 34 % fewer misses, but a weaker and
# less precise kick. The moving balls and the miss penalty stay.
INTERCEPT_REWARD_WEIGHT = 0.0

# --- Privileged targets of the auxiliary head (training only) --------------
# Observation group that the policy never sees. AMPPPO reads it as the
# targets of the auxiliary state head (see rsl_rl/modules/aux_head.py).
AUX_OBS_GROUP = "aux"
# Critic terms that the actor observes without noise or delay: no target.
WORLD_EXACT_TERMS = ("actions", "kick_intensity")
# The ball targets are masked out if the ball is farther than this (m) from
# the torso, or if the ball spawned less than AUX_BALL_MIN_LIFE_STEPS steps
# ago (the delayed actor observation can still show the old ball).
AUX_BALL_MAX_DIST_M = 6.0
AUX_BALL_MIN_LIFE_STEPS = BALL_OBS_MAX_LAG_STEPS + 1


def piplus_amp_kick_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = piplus_amp_flat_env_cfg(play=play)

  # Clip the policy action to the joint limits (see LimitedJointPositionAction).
  # The unclipped actions diverged to 1e3-1e26 through the "last action"
  # observation feedback and collapsed training.
  _a = cfg.actions["joint_pos"]
  cfg.actions["joint_pos"] = amp_mdp.LimitedJointPositionActionCfg(
    entity_name=_a.entity_name,
    actuator_names=_a.actuator_names,
    scale=_a.scale,
    use_default_offset=_a.use_default_offset,
  )

  # The "last action" observation reads the CLIPPED action of the term.
  # mjlab's version reads ActionManager.action, which holds the unclipped
  # policy output (a feedback loop of 1e2-1e3 values). The action-rate penalty
  # stays on the raw output, so that the policy is punished for raw actions
  # beyond the limits.
  for _group in ("actor", "critic"):
    cfg.observations[_group].terms["actions"] = ObservationTermCfg(
      func=amp_mdp.last_action_clipped, params={"action_name": "joint_pos"}
    )

  # --- Terrain: flat plane with the booster_mjlab contact model -----------
  # Like the booster_mjlab Flat-Amp task: a plane (piplus_amp_flat_env_cfg)
  # with a randomized short-turf contact compliance and friction range. The
  # contact budgets stay at the flat cfg's values.
  cfg.scene.terrain.collisions = terrain_collisions()
  # MuJoCo uses the contact parameters of the geom with the higher priority
  # alone. The floor (priority 1) outranks the robot (priority 0), so the
  # randomized floor friction and turf compliance apply in every robot-floor
  # contact without blending. The ball (priority 2) outranks the floor, so its
  # own friction and compliance apply in every ball contact.
  _robot = cfg.scene.entities["robot"]
  _robot.collisions = tuple(
    dataclasses.replace(_c, priority=0) for _c in _robot.collisions
  )
  # Short-turf contact compliance, one draw per env at startup.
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
  # Booster foot friction range (the AMP base cfg uses 0.3 to 1.2), drawn on
  # the floor geom because the floor decides the robot-floor friction. One
  # draw per env, as for the shared foot friction before.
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

  # --- Ball entity --------------------------------------------------------
  cfg.scene.entities[BALL_NAME] = get_ball_cfg()

  # --- Ball physics randomization ------------------------------------------
  # Sampled once per env at startup (matching foot_friction/base_com below),
  # not resampled every episode.
  cfg.events["ball_size"] = EventTermCfg(
    mode="startup",
    func=dr.geom_size,
    params={
      "asset_cfg": SceneEntityCfg(BALL_NAME, geom_names=(BALL_GEOM_NAME,)),
      "operation": "scale",
      "distribution": _BALL_SIZE_MASS_DIST,
      "ranges": BALL_SIZE_MASS_SCALE_RANGE,
      "axes": [0],  # radius, for a sphere geom.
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
  cfg.events["ball_sliding_friction"] = EventTermCfg(
    mode="startup",
    func=dr.geom_friction,
    params={
      "asset_cfg": SceneEntityCfg(BALL_NAME, geom_names=(BALL_GEOM_NAME,)),
      "operation": "abs",
      "distribution": "log_uniform",
      "ranges": BALL_SLIDING_FRICTION_RANGE,
      "axes": [0],
    },
  )
  cfg.events["ball_rolling_friction"] = EventTermCfg(
    mode="startup",
    func=dr.geom_friction,
    params={
      "asset_cfg": SceneEntityCfg(BALL_NAME, geom_names=(BALL_GEOM_NAME,)),
      "operation": "abs",
      "distribution": "log_uniform",
      "ranges": BALL_ROLLING_FRICTION_RANGE,
      "axes": [2],
    },
  )
  cfg.events["ball_torsional_friction"] = EventTermCfg(
    mode="startup",
    func=dr.geom_friction,
    params={
      "asset_cfg": SceneEntityCfg(BALL_NAME, geom_names=(BALL_GEOM_NAME,)),
      "operation": "abs",
      "distribution": "log_uniform",
      "ranges": BALL_TORSIONAL_FRICTION_RANGE,
      "axes": [1],
    },
  )

  # --- Per-foot ball contact sensors ---------------------------------------
  # Used only by cross_foot_touch_penalty below (which foot touched the ball
  # first each life) -- NOT for a foot-restriction termination, there isn't
  # one anymore.
  # history_length=4 (matching cfg.decimation) + "force" in fields: makes
  # contact_sensor_touched (mdp/rewards.py) see EVERY physics substep within
  # a control step, not just the last one -- a fast strike-and-separate can
  # happen entirely within one step's decimation loop and be invisible to
  # `found` (sampled once per step) alone.
  r_foot_ball_cfg = ContactSensorCfg(
    name="r_foot_ball_contact",
    primary=ContactMatch(mode="subtree", pattern=RIGHT_FOOT_SUBTREE, entity="robot"),
    secondary=ContactMatch(mode="body", pattern=BALL_ENTITY_BODY_NAME, entity=BALL_NAME),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )
  l_foot_ball_cfg = ContactSensorCfg(
    name="l_foot_ball_contact",
    primary=ContactMatch(mode="subtree", pattern=LEFT_FOOT_SUBTREE, entity="robot"),
    secondary=ContactMatch(mode="body", pattern=BALL_ENTITY_BODY_NAME, entity=BALL_NAME),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (r_foot_ball_cfg, l_foot_ball_cfg)

  # --- Drop the velocity command; add ball-relative observations ----------
  cfg.commands.pop("twist", None)
  cfg.curriculum.pop("command_vel", None)
  ball_obs_terms = {
    "ball_pos_b": ObservationTermCfg(
      func=amp_mdp.object_pos_b,
      params={
        "object_cfg": SceneEntityCfg(BALL_NAME),
        "anchor_cfg": SceneEntityCfg("robot", body_names=(ANCHOR_NAME,)),
      },
    ),
    # Ball velocity: critic (value function) only, popped from the actor
    # below. The real robot has no direct way to sense the ball's velocity
    # (no privileged simulator state), so the policy shouldn't get to
    # condition on it -- the critic keeps it as privileged ground truth for a
    # better value estimate, standard asymmetric actor-critic.
    "ball_lin_vel_b": ObservationTermCfg(
      func=amp_mdp.object_lin_vel_b,
      params={
        "object_cfg": SceneEntityCfg(BALL_NAME),
        "anchor_cfg": SceneEntityCfg("robot", body_names=(ANCHOR_NAME,)),
      },
    ),
    # One-hot [kicking, post_kick] -- see kick_state_obs docstring. Critic
    # (value function) only: popped from the actor below. The real robot
    # has no privileged/perfectly-labeled signal for "am I in the post-kick
    # window" -- that's exactly the kind of task-internal bookkeeping state
    # the policy shouldn't get to condition on directly.
    "kick_state": ObservationTermCfg(func=amp_mdp.kick_state_obs),
    # Target kick direction (env.kick_dir_world), rotated into the robot
    # base's yaw frame -- see kick_dir_heading_b docstring. Without this the
    # policy has no way to know which direction is currently being asked
    # for (kick_direction/kick_impact score against it, but nothing exposed
    # it as an observation before). Critic gets this clean copy; actor's is
    # overridden below with a noisy variant.
    "kick_dir_b": ObservationTermCfg(
      func=amp_mdp.kick_dir_heading_b,
      params={"robot_cfg": SceneEntityCfg("robot")},
    ),
    # Commanded kick intensity in [0, 1] (env.kick_intensity) -- see
    # kick_intensity_obs docstring. A task command, not a sensed quantity, so
    # actor and critic both get the exact value, no noise/delay.
    "kick_intensity": ObservationTermCfg(func=amp_mdp.kick_intensity_obs),
  }
  for grp_name in ("actor", "critic"):
    grp = cfg.observations[grp_name]
    grp.terms.pop("command", None)
    # Copy (not share) the term objects -- ball_obs_terms's dict values would
    # otherwise be the SAME ObservationTermCfg instances in both groups, so
    # adding actor-only noise below would leak into the critic's ground truth.
    for name, term in ball_obs_terms.items():
      grp.terms[name] = copy.copy(term)
  # ball_lin_vel_b and kick_state are critic-only -- see their dict entries above.
  cfg.observations["actor"].terms.pop("ball_lin_vel_b", None)
  cfg.observations["actor"].terms.pop("kick_state", None)

  # Actor-only ball position noise (critic keeps ground truth): models a noisy
  # ball-tracking perception (e.g. vision) rather than perfect state. The noise
  # is the same before and after a kick.
  cfg.observations["critic"].history_length = CRITIC_HISTORY_STEPS
  cfg.observations["actor"].terms["ball_pos_b"] = ObservationTermCfg(
    func=amp_mdp.object_pos_b_noisy_delayed_world,
    params={
      "object_cfg": SceneEntityCfg(BALL_NAME),
      "anchor_cfg": SceneEntityCfg("robot", body_names=(ANCHOR_NAME,)),
      "std": 0.0175,
      "std_post_kick": 0.0175,  # equal to std: no extra noise after a kick
      # Range/bearing noise stacked on top of the isotropic std above (see
      # object_pos_b_noisy docstring) -- NOT env.kick_dir_world, just the
      # ball's own local-frame position treated as polar coordinates.
      "range_noise_std": 0.01,
      "bearing_noise_std_deg": 2.0,
      "min_lag": BALL_OBS_MIN_LAG_STEPS,
      "max_lag": BALL_OBS_MAX_LAG_STEPS,
      "tanh_scale": BALL_POS_TANH_SCALE_M,
      "freeze_prob_range": BALL_OBS_FREEZE_PROB_RANGE,
    },
  )
  # Actor-only noisy kick-direction observation: Gaussian noise on the
  # underlying yaw angle (not the raw vector -- see kick_dir_heading_b_noisy
  # docstring for why), std ~5deg. Overrides the clean copy from the loop
  # above (can't use the generic per-component GaussianNoiseCfg here without
  # corrupting the unit-norm representation).
  cfg.observations["actor"].terms["kick_dir_b"] = ObservationTermCfg(
    func=amp_mdp.kick_dir_heading_b_noisy,
    params={"robot_cfg": SceneEntityCfg("robot"), "std_rad": math.radians(5.0)},
    # Random up-to-0.1s delay (5 steps), same as ball_pos_b above -- delaying a buffered
    # sequence of already-unit-norm vectors just returns an older valid one,
    # so this doesn't reintroduce the norm-corruption issue noise did.
    delay_min_lag=BALL_OBS_MIN_LAG_STEPS,
    delay_max_lag=BALL_OBS_MAX_LAG_STEPS,
  )

  # The encoder bias (event "encoder_bias") shifts the motor target. The actor
  # must also read the biased joint angle, as on the real robot. The critic keeps
  # the true angle.
  _term = cfg.observations["actor"].terms["joint_pos"]
  cfg.observations["actor"].terms["joint_pos"] = dataclasses.replace(
    _term, params={**_term.params, "biased": True}
  )

  # Per-term history of the actor (after the last change of an actor term).
  _set_actor_term_history(cfg.observations["actor"])

  # --- Targets of the world head (training only) ---------------------------
  # The clean present state that the critic sees: all critic terms without
  # history. AMPPPO trains a linear head on the actor to predict it (see
  # rsl_rl/modules/aux_head.py). The policy does not see this group. The term
  # "ball_valid" masks the terms with the prefix "ball_" if the ball is too far
  # or new (naming rule of AuxStateHead).
  _ball = SceneEntityCfg(BALL_NAME)
  _anchor = SceneEntityCfg("robot", body_names=(ANCHOR_NAME,))
  # Terms that the actor gets exactly are left out.
  world_terms = {
    name: copy.deepcopy(term)
    for name, term in cfg.observations["critic"].terms.items()
    if term is not None and name not in WORLD_EXACT_TERMS
  }
  world_terms["ball_valid"] = ObservationTermCfg(
    func=amp_mdp.aux_ball_valid,
    params={
      "object_cfg": _ball,
      "anchor_cfg": _anchor,
      "max_dist": AUX_BALL_MAX_DIST_M,
      "min_life_steps": AUX_BALL_MIN_LIFE_STEPS,
    },
  )
  cfg.observations[AUX_OBS_GROUP] = ObservationGroupCfg(
    terms=world_terms, concatenate_terms=True, enable_corruption=False
  )

  # --- Drop velocity-tracking rewards; add ball-approach + kick rewards ----
  for name in ("track_anchor_linear_velocity", "track_anchor_angular_velocity", "foot_slip"):
    cfg.rewards.pop(name, None)
  # History: 1.0 -> 5.0 -> 12.0 -> 6.0 -> 12.0 -> 6.0 -> 4.0 -> 6.0 -> 4.0 --
  # simplified back to a direct move-toward-the-ball reward (no more
  # structured "approach point" state, see BALL_DIST_RANGE/BALL_ANGLE_RANGE_DEG
  # above) now that kick_contact_cycle no longer gates contact on a
  # position/orientation "ready" state -- the robot may kick as soon as it
  # reaches the ball, so there's nothing left for an approach point to set up.
  # Now scored against the approach field (two slots behind the ball, see
  # APPROACH_SLOT_* above) instead of the straight line to the ball.
  cfg.rewards["move_to_ball"] = RewardTermCfg(
    func=amp_mdp.move_along_approach_field,
    weight=6.0,  # was 4.0; slow kicks get up to 2x more (slow_boost)
    params={
      "object_cfg": SceneEntityCfg(BALL_NAME),
      "anchor_cfg": SceneEntityCfg("robot", body_names=(ANCHOR_NAME,)),
      "slot_back": APPROACH_SLOT_BACK,
      "slot_lateral": APPROACH_SLOT_LATERAL,
      "keepout_radius": APPROACH_KEEPOUT_RADIUS,
      "softness": APPROACH_KEEPOUT_SOFTNESS,
      "circle_fade": APPROACH_CIRCLE_FADE,
      "lane_half_width": APPROACH_LANE_HALF_WIDTH,
      "lane_strength": APPROACH_LANE_STRENGTH,
      "lane_behind_gain": APPROACH_LANE_BEHIND_GAIN,
      "max_speed": APPROACH_MAX_SPEED,
      "slow_boost": 1.0,
    },
  )
  # Significant flat penalty for standing still before the ball's been
  # touched (per ball "life", so this re-arms after every kick too) -- the
  # standing-still local optimum kept surviving previous reward-scale fixes,
  # so this directly targets it rather than relying on move_to_ball's
  # incentive alone.
  cfg.rewards["standing_still"] = RewardTermCfg(
    func=amp_mdp.standing_still_penalty,
    weight=-5.0,
    params={
      "anchor_cfg": SceneEntityCfg("robot", body_names=(ANCHOR_NAME,)),
      "vel_threshold": 0.15,
    },
  )
  # Penalize the robot's own speed during the post-kick window -- encourages
  # it to stop/settle after striking the ball instead of running through or
  # past it while the ball is still being "farmed" for kick_impact reward.
  cfg.rewards["post_kick_stop"] = RewardTermCfg(
    func=amp_mdp.post_kick_velocity_penalty,
    weight=-3.0,  # was -0.3: the robot kept walking after the strike
    params={
      "anchor_cfg": SceneEntityCfg("robot", body_names=(ANCHOR_NAME,)),
      # The robot must be at rest 0.5 s after the kick: no penalty before.
      "delay_s": POST_KICK_REST_DELAY_S,
      "window_s": KICK_WINDOW_S,
    },
  )
  # Small dense reward for facing the ball (mirrors mjxperiment's
  # _reward_orient_to_ball) -- helps line up a proper kick approach rather
  # than arriving side-on or backing into it. Plain "face the ball" the whole
  # time now (no more switching to face the target kick direction once
  # "ready" -- that state no longer exists, see move_to_ball above).
  cfg.rewards["torso_orient_to_ball"] = RewardTermCfg(
    func=amp_mdp.torso_orient_to_object,
    weight=0.5,
    params={
      "object_cfg": SceneEntityCfg(BALL_NAME),
      "anchor_cfg": SceneEntityCfg("robot", body_names=(ANCHOR_NAME,)),
      "adaptive_foot_offset": KICK_APPROACH_OFFSET_MAGNITUDE,
      "foot_select_angle_threshold_deg": KICK_FOOT_SELECT_ANGLE_THRESHOLD_DEG,
    },
  )
  # Penalty when a ball that was shot at the robot passes it untouched (see
  # BALL_MISS_PENALTY_WEIGHT).
  cfg.rewards["ball_missed"] = RewardTermCfg(
    func=amp_mdp.ball_missed_penalty,
    weight=BALL_MISS_PENALTY_WEIGHT,
  )
  # Reward for moving toward the path of a fast shot ball (see
  # INTERCEPT_* constants). It is zero for static balls, so it has no effect
  # before the shot ball curriculum starts.
  if INTERCEPT_REWARD_WEIGHT != 0.0:
    cfg.rewards["intercept_path"] = RewardTermCfg(
      func=amp_mdp.intercept_path_reward,
      weight=INTERCEPT_REWARD_WEIGHT,
      params={
        "object_cfg": SceneEntityCfg(BALL_NAME),
        "anchor_cfg": SceneEntityCfg("robot", body_names=(ANCHOR_NAME,)),
        "min_ball_speed": INTERCEPT_MIN_BALL_SPEED,
        "min_along": INTERCEPT_MIN_ALONG,
        "deadband": INTERCEPT_DEADBAND,
        "ramp": INTERCEPT_RAMP,
        "max_speed": INTERCEPT_MAX_SPEED,
      },
    )
  # Small penalty for foot sliding while grounded. mdp.feet_slip (mjlab base,
  # used by the locomotion task) gates this on a velocity command's magnitude;
  # the kick task has none, so this is the unconditional variant.
  cfg.rewards["foot_slip"] = RewardTermCfg(
    func=amp_mdp.foot_slip_penalty,
    weight=-0.1,
    params={
      "sensor_name": "feet_ground_contact",
      "asset_cfg": SceneEntityCfg("robot", site_names=SITE_NAMES),
    },
  )
  # No air-time reward (foot_air_time removed): the short-swing penalty below
  # is the only gait shaping term for the step length.
  # Penalty for a swing shorter than MIN_SWING_PENALTY_S (micro steps,
  # stutter). The value is given once per swing at touchdown, so the weight is
  # large (the reward manager multiplies by the step time). A curriculum below
  # switches it on after the kick is learned.
  cfg.rewards["short_swing"] = RewardTermCfg(
    func=amp_mdp.short_swing_penalty,
    weight=-80.0,
    params={"sensor_name": "feet_ground_contact", "min_air_time": MIN_SWING_PENALTY_S},
  )
  # Tiny torque penalty (not present anywhere in the kick task's reward set
  # before this): mdp.joint_torques_l2 is mjlab's built-in L2 actuator-force
  # cost, small enough to just discourage needlessly forceful motion without
  # fighting the kick_impact incentive.
  cfg.rewards["joint_torques_l2"] = RewardTermCfg(
    func=amp_mdp.joint_torques_l2,
    weight=-3.0e-6,  # was -1e-5
  )
  # ball_kick_contact/kick_impact bumped ~40x (2.0->80.0, 1.0->40.0): even
  # with AMP back at its original weight, the policy still converged to standing
  # still -- track_root_height/body_ang_vel_xy_l2 already reward a stable stance,
  # and is_terminated=-200 makes any fall-risking approach-and-kick attempt look
  # very unattractive in expectation, so the ball-contact/impact incentives need
  # to be large enough to actually outweigh that safe local optimum.
  #
  # ball_kick_contact_reward (not object_contact_reward, not
  # first_object_contact_reward): the continuous per-step version paid out
  # for every step of contact, so the policy learned to just rest the foot on
  # the ball instead of kicking it -- one-shot per ball "life" removes that
  # exploit. Sourced from kick_contact_cycle's ball-velocity-based contact
  # detection (not a foot/ball contact sensor: a fast kick can make contact
  # and separate again within a single RL step's physics substeps, which a
  # sensor sampled once per RL step can silently miss even though the kick
  # was genuine -- confirmed empirically, see kick_contact_cycle's
  # docstring). Foot-gated: full reward only if the foot that actually struck
  # the ball was the one select_kick_foot_is_left says should have been used
  # (given the ball's position/target angle at that moment); a 50% penalty
  # (wrong_foot_penalty) if the other foot struck it instead.
  cfg.rewards["ball_kick_contact"] = RewardTermCfg(
    func=amp_mdp.ball_kick_contact_reward,
    weight=80.0,
    params={"wrong_foot_penalty": 0.5},
  )
  # weight=10.0 (bumped 5x from 2.0): kick_impact's raw speed+height term is
  # tanh-saturated to [0, 1) (see rewards.py), so this weight IS the max
  # achievable reward (~10.0 for a maxed-out kick) instead of an unbounded
  # multiplier -- still bounded/predictable, just a stronger incentive to
  # actually connect well rather than settle for a token tap. Also gated by
  # dir_sigma (see _kick_dir_factor, rewards.py): a wrong-direction kick isn't
  # just under-rewarded, it goes negative once outside the tolerance cone.
  # Weight 45: the old kick_impact paid 45 per second of window on average
  # (over the intensities) for a perfect kick (20 at high intensity, up to 120
  # at the lowest). Now a perfect kick pays the same at every intensity.
  cfg.rewards["kick_impact"] = RewardTermCfg(
    func=amp_mdp.kick_impact_reward,
    weight=45.0,
    params={
      "ball_cfg": SceneEntityCfg(BALL_NAME),
      "dir_sigma": KICK_DIR_SIGMA_START,
      "speed_sigma": KICK_SPEED_SIGMA_START,
      "strictness": 0.0,
    },
  )
  # Rewards/penalizes the ball's post-kick direction against a randomly
  # sampled target (env.kick_dir_world, resampled every ball reset -- see
  # events.py). sigma starts very broad (direction essentially doesn't matter)
  # and narrows over training via the narrow_kick_direction curriculum below.
  cfg.rewards["kick_direction"] = RewardTermCfg(
    func=amp_mdp.kick_direction_reward,
    weight=2.0,
    params={
      "ball_cfg": SceneEntityCfg(BALL_NAME),
      "sigma": KICK_DIR_SIGMA_START,
      "min_ball_speed": 0.1,
    },
  )
  # Separate height reward (was part of kick_impact). Weight 5: a ball that
  # leaves the ground by 0.5 m gives ~0.76 * 5 per second of window.
  cfg.rewards["kick_height"] = RewardTermCfg(
    func=amp_mdp.kick_height_reward,
    weight=5.0,
    params={
      "ball_cfg": SceneEntityCfg(BALL_NAME),
      "height_scale": 0.5,
      "dir_sigma": KICK_DIR_SIGMA_START,
    },
  )
  # Bumped (was -0.2): a proper side-foot kick now pays off twice over --
  # avoiding this penalty AND collecting the full kick_impact style multiplier
  # above -- while front/back or outside contact are hit by both this penalty
  # AND a heavily discounted (or zero) kick_impact. Extended to both feet
  # independently (was right-foot only) -- kicking is no longer restricted
  # to one foot, so misalignment should be checked/penalized for whichever
  # foot is actually close to the ball, not just the right one.
  cfg.rewards["foot_ball_alignment_right"] = RewardTermCfg(
    func=amp_mdp.foot_medial_alignment_penalty,
    weight=-0.5,
    params={
      "ball_cfg": SceneEntityCfg(BALL_NAME),
      "foot_cfg": SceneEntityCfg("robot", body_names=(RIGHT_FOOT_SUBTREE,)),
      "medial_sign": 1.0,  # +Y is medial for the right foot (see rewards.py docstring).
      "close_dist": FOOT_ALIGNMENT_CLOSE_DIST,
    },
  )
  cfg.rewards["foot_ball_alignment_left"] = RewardTermCfg(
    func=amp_mdp.foot_medial_alignment_penalty,
    weight=-0.5,
    params={
      "ball_cfg": SceneEntityCfg(BALL_NAME),
      "foot_cfg": SceneEntityCfg("robot", body_names=(LEFT_FOOT_SUBTREE,)),
      "medial_sign": -1.0,  # -Y is medial for the left foot (see rewards.py docstring).
      "close_dist": FOOT_ALIGNMENT_CLOSE_DIST,
    },
  )
  # Significant penalty for a foot swinging in closer than FOOT_BASE_MIN_DIST
  # to the base_link -- discourages unnatural tucked-leg poses instead of
  # actually stepping/reaching out toward the ball.
  cfg.rewards["foot_base_proximity_right"] = RewardTermCfg(
    func=amp_mdp.foot_base_proximity_penalty,
    weight=-50.0,
    params={
      "foot_cfg": SceneEntityCfg("robot", body_names=(RIGHT_FOOT_SUBTREE,)),
      "base_cfg": SceneEntityCfg("robot", body_names=(ROOT_NAME,)),
      "min_dist": FOOT_BASE_MIN_DIST,
    },
  )
  cfg.rewards["foot_base_proximity_left"] = RewardTermCfg(
    func=amp_mdp.foot_base_proximity_penalty,
    weight=-50.0,
    params={
      "foot_cfg": SceneEntityCfg("robot", body_names=(LEFT_FOOT_SUBTREE,)),
      "base_cfg": SceneEntityCfg("robot", body_names=(ROOT_NAME,)),
      "min_dist": FOOT_BASE_MIN_DIST,
    },
  )
  # Discourage double-touching the ball with both feet: once one foot has
  # touched it first (this ball "life"), the other foot subsequently also
  # touching is penalized -- kicking should be a single clean strike with
  # one foot, not both feet fumbling at it.
  cfg.rewards["cross_foot_touch"] = RewardTermCfg(
    func=amp_mdp.cross_foot_touch_penalty,
    weight=-30.0,
    params={
      "right_sensor_name": "r_foot_ball_contact",
      "left_sensor_name": "l_foot_ball_contact",
    },
  )

  # --- Ball spawn (reset) + contact-driven reward window/reset (every step) --
  # Params of the shot balls, shared by the reset event and the respawn in
  # kick_contact_cycle. The curriculum "ball_shot_prob" below changes
  # "shot_prob" in both terms.
  def _shot_params() -> dict:
    return {
      "shot_prob": BALL_SHOT_PROB_START,
      "shot_dist_range": BALL_SHOT_DIST_RANGE,
      "shot_bearing_deg": BALL_SHOT_BEARING_DEG,
      "shot_arrival_speed_min": BALL_SHOT_ARRIVAL_SPEED_MIN,
      "shot_arrival_speed_max": BALL_SHOT_ARRIVAL_SPEED_MAX_START,
      "shot_aim_std": BALL_SHOT_AIM_STD,
      "shot_max_launch_speed": BALL_SHOT_MAX_LAUNCH_SPEED,
      "shot_min_target_speed": BALL_SHOT_MIN_TARGET_SPEED,
    }

  cfg.events["reset_ball"] = EventTermCfg(
    func=amp_mdp.reset_ball_near_robot,
    mode="reset",
    params={
      "robot_cfg": SceneEntityCfg("robot"),
      "ball_cfg": SceneEntityCfg(BALL_NAME),
      "dist_range": BALL_DIST_RANGE,
      "angle_range_deg": BALL_ANGLE_RANGE_DEG,
      "kick_dir_cone_deg": KICK_DIR_CONE_DEG,
      **_shot_params(),
    },
  )
  # Random ball nudge every 0.5 to 3 s per env (not during the post-kick
  # window): rolls the ball from a few cm up to about 2 m, so the robot must
  # keep re-approaching a moving ball instead of waiting for the next reset.
  cfg.events["random_ball_push"] = EventTermCfg(
    func=amp_mdp.random_ball_push,
    mode="interval",
    interval_range_s=BALL_PUSH_INTERVAL_S,
    params={
      "ball_cfg": SceneEntityCfg(BALL_NAME),
      "distance_range": BALL_PUSH_DISTANCE_RANGE,
      "ramp_iterations": BALL_PUSH_RAMP_ITERATIONS,
    },
  )
  cfg.events["kick_contact_cycle"] = EventTermCfg(
    func=amp_mdp.kick_contact_cycle,
    mode="step",
    params={
      "robot_cfg": SceneEntityCfg("robot"),
      "ball_cfg": SceneEntityCfg(BALL_NAME),
      # Both feet, foot-agnostic: at the moment of a kick, style (contact
      # quality) is scored using whichever of these two is actually closer
      # to the ball, not always the right foot -- see kick_contact_cycle's
      # docstring (mdp/events.py).
      "foot_body_names": (RIGHT_FOOT_SUBTREE, LEFT_FOOT_SUBTREE),
      "medial_signs": (1.0, -1.0),  # +Y medial for right, -Y medial for left (see rewards.py docstring).
      "window_s": KICK_WINDOW_S,
      "min_ball_travel": KICK_MIN_BALL_TRAVEL,
      # The weakest kick (1 m/s, intensity 0) must open the kick window.
      "impact_speed_threshold": 0.15,
      "dist_range": BALL_DIST_RANGE,
      "angle_range_deg": BALL_ANGLE_RANGE_DEG,
      "kick_dir_cone_deg": KICK_DIR_CONE_DEG,
      "anchor_body_name": ANCHOR_NAME,
      "angle_threshold_deg": KICK_FOOT_SELECT_ANGLE_THRESHOLD_DEG,
      "right_ball_sensor_name": "r_foot_ball_contact",
      "left_ball_sensor_name": "l_foot_ball_contact",
      "miss_margin": BALL_MISS_MARGIN,
      "shot_kick_min_speed": BALL_SHOT_KICK_MIN_SPEED,
      **_shot_params(),
    },
  )

  # --- RSI + AMP reference clips: kicks + the run trajectory ---------------
  # KickAndRun/ (symlinks into Kick/ + WalkandRun/piplus_run1_subject2.npz, see
  # rl_cfg.py) is also used for RSI now: episodes sometimes start mid-run
  # instead of only mid-kick-sequence, matching the same broadened reference
  # the AMP discriminator (amp_motion_files) trains against.
  _motion_base = os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "..", "assets", "motions", "piplus", "amp"
  )
  _motion_dir = os.path.abspath(os.path.join(_motion_base, "KickAndRun"))
  cfg.events["init_motion_loader"].params["motion_dir"] = _motion_dir
  cfg.events["init_motion_loader"].params["recovery_dir"] = _motion_dir
  cfg.events["reset_from_motion"].params["motion_dir"] = _motion_dir

  # --- Curricula -------------------------------------------------------------
  # Tighten the foot-slip penalty at iteration 10000, once kicking is
  # established, to clean up the gait rather than fight exploration early on.
  # (joint_torques_l2 used to also bump here -- moved to its own, much
  # earlier and stronger bump below, alongside action_rate_l2.)
  cfg.curriculum["bump_penalties"] = CurriculumTermCfg(
    func=amp_mdp.bump_reward_weight_at_step,
    params={
      "reward_names": ["foot_slip"],
      "step": 10000 * 24,
      "scale": 3.0,
    },
  )
  # Tighten the torque/action-rate penalties at iteration 3000 -- much
  # earlier than the foot-slip bump above, to clamp down on jerky/forceful
  # motion well before the kick-direction curriculum below starts demanding
  # accuracy. scale=8.0 turned out too strong; brought down to a middle
  # ground between that and no bump at all.
  cfg.curriculum["bump_control_penalties"] = CurriculumTermCfg(
    func=amp_mdp.bump_reward_weight_at_step,
    params={
      "reward_names": ["joint_torques_l2"],
      "step": 3000 * 24,
      "scale": 4.0,
    },
  )
  # Action-rate penalty in three stages: base -0.01, x4 at iteration 3000 (as
  # for the torque penalty above), and x8 at iteration 10000 (-0.08, twice the
  # old final value). The late stage comes after kicking is established.
  cfg.curriculum["stage_action_rate"] = CurriculumTermCfg(
    func=amp_mdp.stage_reward_weight_scale,
    params={
      "reward_names": ["action_rate_l2"],
      "stages": [(3000 * 24, 4.0), (10000 * 24, 8.0)],
    },
  )
  # Short-swing penalty: off until iteration 3000, half weight until 6000,
  # then the full weight (-80 per unit of squared shortfall at touchdown).
  cfg.curriculum["stage_short_swing"] = CurriculumTermCfg(
    func=amp_mdp.stage_reward_weight_scale,
    params={
      "reward_names": ["short_swing"],
      "stages": [(0, 0.0), (3000 * 24, 0.5), (6000 * 24, 1.0)],
    },
  )
  # Completely drop ball_kick_contact's one-shot reward at iteration 2000 --
  # it exists purely to bootstrap discovering ball contact at all; once
  # that's established this early, kick_impact/kick_direction (which score
  # contact QUALITY, not just its occurrence) should drive the rest without
  # a flat +80 one-off still on offer.
  cfg.curriculum["drop_ball_kick_contact"] = CurriculumTermCfg(
    func=amp_mdp.bump_reward_weight_at_step,
    params={
      "reward_names": ["ball_kick_contact"],
      "step": 2000 * 24,
      "scale": 0.0,
    },
  )
  # The foot alignment penalty only helps to find the first side-foot kicks.
  cfg.curriculum["drop_foot_alignment"] = CurriculumTermCfg(
    func=amp_mdp.bump_reward_weight_at_step,
    params={
      "reward_names": ["foot_ball_alignment_right", "foot_ball_alignment_left"],
      "step": FOOT_ALIGNMENT_END_ITERATION * 24,
      "scale": 0.0,
    },
  )
  # Narrow kick_direction_reward's tolerance (45deg -> 15deg) over iterations
  # 2000-14000 -- was 2000-7000 -> 5deg, but that let the tolerance finish
  # tightening well before the policy could reliably hit it, flipping
  # kick_impact/kick_direction (both SIGNED, -1 to +1) from net-positive to
  # net-negative right at iteration 7000 and collapsing the incentive to
  # commit to a full kick (see git history/commit message for the log
  # evidence). Longer runway + less extreme final tolerance this time.
  # kick_impact's own dir_sigma is narrowed on the exact same schedule so the
  # "wrong direction gets penalized" gate in both terms tightens together.
  cfg.curriculum["narrow_kick_direction"] = CurriculumTermCfg(
    func=amp_mdp.anneal_reward_param_linear,
    params={
      "reward_name": "kick_direction",
      "param_name": "sigma",
      "start_step": 2000 * 24,
      "end_step": 14000 * 24,
      "start_value": KICK_DIR_SIGMA_START,
      "end_value": KICK_DIR_SIGMA_END,
    },
  )
  # Narrow the speed tolerance of kick_impact on the same schedule.
  cfg.curriculum["narrow_kick_impact_speed"] = CurriculumTermCfg(
    func=amp_mdp.anneal_reward_param_linear,
    params={
      "reward_name": "kick_impact",
      "param_name": "speed_sigma",
      "start_step": 2000 * 24,
      "end_step": 14000 * 24,
      "start_value": KICK_SPEED_SIGMA_START,
      "end_value": KICK_SPEED_SIGMA_END,
    },
  )
  # Strictness of kick_impact: 0 = every kick pays, 1 = signed quality.
  cfg.curriculum["kick_impact_strictness"] = CurriculumTermCfg(
    func=amp_mdp.anneal_reward_param_linear,
    params={
      "reward_name": "kick_impact",
      "param_name": "strictness",
      "start_step": 2000 * 24,
      "end_step": 14000 * 24,
      "start_value": 0.0,
      "end_value": 1.0,
    },
  )
  # Share of the balls that are shot at the robot (see BALL_SHOT_PROB_*). The
  # logged value "Curriculum/ball_shot_prob" is the present probability.
  cfg.curriculum["ball_shot_prob"] = CurriculumTermCfg(
    func=amp_mdp.anneal_event_param_linear,
    params={
      "event_names": ["reset_ball", "kick_contact_cycle"],
      "param_name": "shot_prob",
      "start_step": BALL_SHOT_RAMP_ITERATIONS[0] * 24,
      "end_step": BALL_SHOT_RAMP_ITERATIONS[1] * 24,
      "start_value": BALL_SHOT_PROB_START,
      "end_value": BALL_SHOT_PROB_END,
    },
  )
  # Maximum arrival speed of the shot balls, on the same schedule: the first
  # shot balls roll slowly.
  cfg.curriculum["ball_shot_speed"] = CurriculumTermCfg(
    func=amp_mdp.anneal_event_param_linear,
    params={
      "event_names": ["reset_ball", "kick_contact_cycle"],
      "param_name": "shot_arrival_speed_max",
      "start_step": BALL_SHOT_RAMP_ITERATIONS[0] * 24,
      "end_step": BALL_SHOT_RAMP_ITERATIONS[1] * 24,
      "start_value": BALL_SHOT_ARRIVAL_SPEED_MAX_START,
      "end_value": BALL_SHOT_ARRIVAL_SPEED_MAX_END,
    },
  )
  cfg.curriculum["narrow_kick_height_dir_gate"] = CurriculumTermCfg(
    func=amp_mdp.anneal_reward_param_linear,
    params={
      "reward_name": "kick_height",
      "param_name": "dir_sigma",
      "start_step": 2000 * 24,
      "end_step": 14000 * 24,
      "start_value": KICK_DIR_SIGMA_START,
      "end_value": KICK_DIR_SIGMA_END,
    },
  )
  cfg.curriculum["narrow_kick_impact_dir_gate"] = CurriculumTermCfg(
    func=amp_mdp.anneal_reward_param_linear,
    params={
      "reward_name": "kick_impact",
      "param_name": "dir_sigma",
      "start_step": 2000 * 24,
      "end_step": 14000 * 24,
      "start_value": KICK_DIR_SIGMA_START,
      "end_value": KICK_DIR_SIGMA_END,
    },
  )
  # Viewer only: domain randomization (friction, COM, ball size/mass, ...) is
  # sampled once per env at startup in training (4096 envs = 4096 draws), but
  # a play session has 1-few envs, so one fixed draw would last the whole
  # session. Resample every startup DR event on each reset instead.
  if play:
    # Semi-transparent ghost ball at the position the actor observes (noise
    # and delay included).
    # PLAY_NO_BALL_NOISE=1 zeroes the actor's ball position noise (the delay
    # stays) to look at a policy without perception noise.
    if os.environ.get("PLAY_NO_BALL_NOISE") == "1":
      _p = cfg.observations["actor"].terms["ball_pos_b"].params
      _p.update(std=0.0, std_post_kick=0.0, range_noise_std=0.0, bearing_noise_std_deg=0.0)
    # PLAY_NO_PUSH=1 removes the random impulses on the robot (the pink force
    # arrows in the viewer).
    if os.environ.get("PLAY_NO_PUSH") == "1":
      cfg.events.pop("impulse", None)
    cfg.scene.entities["ball_ghost"] = get_ball_ghost_cfg()
    cfg.events["ball_obs_ghost"] = EventTermCfg(
      func=amp_mdp.update_ball_obs_ghost,
      mode="step",
      params={
        "ghost_cfg": SceneEntityCfg("ball_ghost"),
        "anchor_cfg": SceneEntityCfg("robot", body_names=(ANCHOR_NAME,)),
      },
    )
    for _ev in cfg.events.values():
      if _ev.mode == "startup" and (
        "mdp.dr" in getattr(_ev.func, "__module__", "")
        or _ev.func is randomize_terrain_contact
        or _ev.func is amp_mdp.randomize_leg_actuators
        or _ev.func is amp_mdp.randomize_gyro_bias
      ):
        _ev.mode = "reset"

  return cfg
