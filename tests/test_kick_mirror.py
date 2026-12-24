"""Unit tests for the left/right mirror of the kick observations (CPU, no simulator).

Run: PYTHONPATH=. .venv/bin/python tests/test_kick_mirror.py (or with pytest)
"""

import torch

from src.tasks.amp_loco.config.piplus.kick_env_cfg import (
  ACTOR_PROPRIO_HISTORY_STEPS,
  BALL_HISTORY_STEPS,
  BALL_HISTORY_TERM,
  CRITIC_HISTORY_STEPS,
)
from src.tasks.amp_loco.config.piplus.kick_symmetry import (
  KICK_ACTOR_LAYOUT,
  KICK_ACTOR_OBS_DIM,
  KICK_CRITIC_TERMS,
  actor_term_slice,
  augment_symmetries_piplus_kick,
  mirror_joints,
  mirror_kick_actor_obs,
  mirror_kick_critic_obs,
)

CRITIC_OBS_DIM = CRITIC_HISTORY_STEPS * sum(d for _, d in KICK_CRITIC_TERMS)


def test_layout_sizes():
  print(f"  actor obs {KICK_ACTOR_OBS_DIM}, critic obs {CRITIC_OBS_DIM}")
  for name, _, hist in KICK_ACTOR_LAYOUT:
    assert hist == (BALL_HISTORY_STEPS if name == BALL_HISTORY_TERM else ACTOR_PROPRIO_HISTORY_STEPS)
  assert CRITIC_OBS_DIM == 788


def test_mirror_twice_is_identity():
  torch.manual_seed(0)
  actor = torch.randn(64, KICK_ACTOR_OBS_DIM)
  critic = torch.randn(64, CRITIC_OBS_DIM)
  assert torch.equal(mirror_kick_actor_obs(mirror_kick_actor_obs(actor)), actor)
  assert torch.equal(mirror_kick_critic_obs(mirror_kick_critic_obs(critic)), critic)
  assert not torch.equal(mirror_kick_actor_obs(actor), actor)


def test_actor_term_major_blocks():
  """Each term block mirrors each of its steps with the term rule."""
  torch.manual_seed(1)
  obs = torch.randn(8, KICK_ACTOR_OBS_DIM)
  out = mirror_kick_actor_obs(obs)
  s, hist, dim = actor_term_slice(BALL_HISTORY_TERM)
  ball, ball_m = obs[:, s : s + hist * dim].reshape(8, hist, dim), out[:, s : s + hist * dim].reshape(8, hist, dim)
  assert torch.equal(ball_m[..., 0], ball[..., 0])
  assert torch.equal(ball_m[..., 1], -ball[..., 1])
  assert torch.equal(ball_m[..., 2], ball[..., 2])
  s, hist, dim = actor_term_slice("joint_pos")
  for h in range(hist):
    step = obs[:, s + h * dim : s + (h + 1) * dim]
    assert torch.equal(out[:, s + h * dim : s + (h + 1) * dim], mirror_joints(step))
  s, hist, dim = actor_term_slice("kick_intensity")
  assert torch.equal(out[:, s : s + hist * dim], obs[:, s : s + hist * dim])


def test_augment_function():
  obs = torch.randn(4, KICK_ACTOR_OBS_DIM)
  aug, _ = augment_symmetries_piplus_kick(obs=obs, actions=None, env=None, obs_type="policy")
  assert aug.shape == (8, KICK_ACTOR_OBS_DIM)
  assert torch.equal(aug[:4], obs) and torch.equal(aug[4:], mirror_kick_actor_obs(obs))
  critic = torch.randn(4, CRITIC_OBS_DIM)
  aug, _ = augment_symmetries_piplus_kick(obs=critic, actions=None, env=None, obs_type="critic")
  assert torch.equal(aug[4:], mirror_kick_critic_obs(critic))


def test_wrong_size_is_an_error():
  for fn, n in ((mirror_kick_actor_obs, KICK_ACTOR_OBS_DIM), (mirror_kick_critic_obs, CRITIC_OBS_DIM)):
    try:
      fn(torch.zeros(2, n + 1))
    except ValueError:
      continue
    raise AssertionError("A wrong observation size must raise ValueError.")


if __name__ == "__main__":
  for name, fn in list(globals().items()):
    if name.startswith("test_") and callable(fn):
      print(name)
      fn()
  print("all tests passed")
