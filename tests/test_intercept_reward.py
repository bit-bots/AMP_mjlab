"""Tests of the reward for moving toward the path of a fast shot ball.

Run from the repository root:
  PYTHONPATH=. .venv/bin/python tests/test_intercept_reward.py
"""

import torch

from src.tasks.amp_loco.mdp.rewards import (
  ball_path_geometry,
  intercept_path_reward_from_state,
)

KW = dict(min_along=0.3, deadband=0.2, ramp=0.6, max_speed=1.5)


def _reward(robot_xy, robot_vel, ball_xy=(0.0, 0.0), ball_vel=(3.0, 0.0), active=True):
  t = lambda v: torch.tensor([v], dtype=torch.float32)  # noqa: E731
  return intercept_path_reward_from_state(
    t(robot_xy), t(robot_vel), t(ball_xy), t(ball_vel),
    torch.tensor([active]), **KW,
  ).item()


def test_geometry():
  along, dist, to_path = ball_path_geometry(
    torch.tensor([[2.0, 1.0]]), torch.tensor([[0.0, 0.0]]), torch.tensor([[3.0, 0.0]])
  )
  assert abs(along.item() - 2.0) < 1e-6
  assert abs(dist.item() - 1.0) < 1e-6
  assert torch.allclose(to_path, torch.tensor([[0.0, -1.0]]))


def test_moving_toward_the_path_is_paid():
  # The robot is 1 m beside the path and moves toward it at 1 m/s. The paid
  # speed there is the maximum (1.5 m/s), so the reward is the speed.
  assert abs(_reward((2.0, 1.0), (0.0, -1.0)) - 1.0) < 1e-6


def test_paid_speed_is_capped():
  assert abs(_reward((2.0, 1.0), (0.0, -3.0)) - 1.5) < 1e-6


def test_paid_speed_falls_to_zero_at_the_lane():
  # 0.5 m from the path: (0.5 - 0.2) / 0.6 = 0.5 of the maximum speed.
  assert abs(_reward((2.0, 0.5), (0.0, -3.0)) - 0.75) < 1e-6


def test_moving_away_is_penalized_down_to_the_maximum_speed():
  assert abs(_reward((2.0, 1.0), (0.0, 1.0)) + 1.0) < 1e-6
  assert abs(_reward((2.0, 1.0), (0.0, 5.0)) + 1.5) < 1e-6


def test_motion_along_the_path_earns_nothing():
  assert abs(_reward((2.0, 1.0), (-2.0, 0.0))) < 1e-6


def test_zero_in_the_lane():
  assert _reward((2.0, 0.1), (0.0, -1.0)) == 0.0
  assert _reward((2.0, 0.1), (0.0, 1.0)) == 0.0


def test_zero_after_the_ball_passed_or_when_not_active():
  assert _reward((-1.0, 1.0), (0.0, -1.0)) == 0.0
  assert _reward((0.2, 1.0), (0.0, -1.0)) == 0.0  # closer than min_along
  assert _reward((2.0, 1.0), (0.0, -1.0), active=False) == 0.0


def test_both_sides_and_other_directions():
  # Path along +y, the robot at x = -1 moves toward the path (+x).
  assert abs(_reward((-1.0, 3.0), (1.0, 0.0), ball_vel=(0.0, 2.0)) - 1.0) < 1e-6
  # Path along -x, the robot below it moves up (+y) toward it.
  assert abs(_reward((-3.0, -1.0), (0.0, 1.0), ball_vel=(-2.0, 0.0)) - 1.0) < 1e-6


def test_batch_and_no_nan_for_a_still_ball():
  out = intercept_path_reward_from_state(
    torch.zeros(4, 2), torch.ones(4, 2), torch.zeros(4, 2), torch.zeros(4, 2),
    torch.ones(4, dtype=torch.bool), **KW,
  )
  assert out.shape == (4,)
  assert torch.isfinite(out).all()


if __name__ == "__main__":
  for name, fn in list(globals().items()):
    if name.startswith("test_"):
      fn()
      print(f"{name}: ok")
  print("all tests passed")
