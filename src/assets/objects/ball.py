"""Soccer ball object for the kick task.

Physical parameters (radius, mass, friction, condim) are copied verbatim from the
mjxperiment kick task's ball_geom (mujoco_playground/_src/locomotion/piplus/xmls/
scene_mjx_kick_flat_terrain.xml), so the retargeted-kick policy sees the same ball
dynamics as the reference deployment env.
"""

import mujoco

from mjlab.entity import EntityCfg

BALL_BODY_NAME = "ball"
BALL_GEOM_NAME = "ball_geom"

BALL_RADIUS = 0.07  # m
BALL_MASS = 0.205  # kg
# (sliding, torsional, rolling) -- condim=6 so torsional/rolling friction apply.
BALL_FRICTION = (0.6, 0.1, 0.1)

# Spawn color (a strong-kick life). kick_contact_cycle (mdp/events.py)
# overwrites geom_rgba directly to BALL_WEAK_RGBA on a weak-kick life, so
# the two are visually distinct in the viewer.
BALL_STRONG_RGBA = (0.85, 0.15, 0.1, 1.0)  # red
BALL_WEAK_RGBA = (0.15, 0.45, 0.85, 1.0)  # blue


def _get_ball_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec()
  body = spec.worldbody.add_body(name=BALL_BODY_NAME)
  body.add_freejoint()
  geom = body.add_geom(
    name=BALL_GEOM_NAME,
    type=mujoco.mjtGeom.mjGEOM_SPHERE,
    size=[BALL_RADIUS, 0.0, 0.0],
    mass=BALL_MASS,
    rgba=list(BALL_STRONG_RGBA),
  )
  geom.friction = list(BALL_FRICTION)
  geom.condim = 6
  # Priority 2 > the terrain (1) and the robot's collision geoms (0): MuJoCo
  # then uses ONLY the ball's friction/condim in every ball contact. With
  # equal or lower priority, the foot (condim 3) would override the ball in
  # foot-ball contact, so the ball's torsional/rolling friction (and its
  # sliding-friction randomization) had no effect on a kick.
  geom.priority = 2
  geom.contype = 1
  geom.conaffinity = 1
  return spec


def get_ball_cfg(
  spawn_pos: tuple[float, float, float] = (0.7, 0.0, BALL_RADIUS),
) -> EntityCfg:
  """Fresh ball EntityCfg (avoids shared-mutation issues).

  ``spawn_pos`` is only the fallback pose used when nothing else positions the
  ball (e.g. before the first reset event runs); the kick task's reset/resample
  events place it randomly relative to the robot every episode.
  """
  return EntityCfg(
    init_state=EntityCfg.InitialStateCfg(pos=spawn_pos),
    spec_fn=_get_ball_spec,
  )


BALL_GHOST_RGBA = (0.2, 0.9, 0.3, 0.4)  # semi-transparent green


def _get_ball_ghost_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec()
  body = spec.worldbody.add_body(name=BALL_BODY_NAME + "_ghost")
  body.add_geom(
    name=BALL_GEOM_NAME + "_ghost",
    type=mujoco.mjtGeom.mjGEOM_SPHERE,
    size=[BALL_RADIUS, 0.0, 0.0],
    rgba=list(BALL_GHOST_RGBA),
    contype=0,
    conaffinity=0,
  )
  return spec


def get_ball_ghost_cfg() -> EntityCfg:
  """Fixed (mocap), non-colliding ball for the viewer: marks the ball position
  that the actor observes (noise and delay included)."""
  return EntityCfg(spec_fn=_get_ball_ghost_spec)


# Ball stop "behind" line for the viewer (see ball_behind_start in
# mdp/rewards.py): a thin red strip on the ground, BALL_STOP_LINE_HALF_LEN m
# to each side, moved by update_ball_stop_line (mdp/events.py).
BALL_STOP_LINE_RGBA = (0.9, 0.1, 0.1, 0.8)  # red
BALL_STOP_LINE_HALF_LEN = 1.5  # m
BALL_STOP_LINE_HALF_WIDTH = 0.01  # m


def _get_ball_stop_line_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec()
  body = spec.worldbody.add_body(name="ball_stop_line")
  # Long axis along local y: the body's x axis is the start heading.
  body.add_geom(
    name="ball_stop_line_geom",
    type=mujoco.mjtGeom.mjGEOM_BOX,
    size=[BALL_STOP_LINE_HALF_WIDTH, BALL_STOP_LINE_HALF_LEN, 0.001],
    rgba=list(BALL_STOP_LINE_RGBA),
    contype=0,
    conaffinity=0,
  )
  return spec


def get_ball_stop_line_cfg() -> EntityCfg:
  """Fixed (mocap), non-colliding red line on the ground for the viewer: the
  line behind which a stopped ball does not count as a success."""
  return EntityCfg(spec_fn=_get_ball_stop_line_spec)
