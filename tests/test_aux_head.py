"""Unit tests for the auxiliary state head (CPU, no simulator).

Run: PYTHONPATH=. .venv/bin/python tests/test_aux_head.py (or with pytest)
"""

import torch

from rsl_rl.modules import ActorCritic
from rsl_rl.modules.aux_head import AuxStateHead, actor_feature_dim, actor_features

TERMS = [("ball_pos_b", 3), ("ball_pos_future_b", 3), ("ball_lin_vel_b", 3), ("base_lin_vel", 3), ("ball_valid", 1)]


def _policy():
  return ActorCritic(10, 12, 4, actor_hidden_dims=[32, 16], critic_hidden_dims=[32, 16])


def test_split_and_mask():
  head = AuxStateHead(16, TERMS)
  assert head.input_dim == 13 and head.target_dim == 12
  obs = torch.arange(26, dtype=torch.float32).reshape(2, 13)
  obs[0, 12] = 1.0
  obs[1, 12] = 0.0
  targets, mask = head.split(obs)
  assert torch.equal(targets, obs[:, :12])
  # Ball terms follow "ball_valid", the base velocity is always valid.
  assert mask[0].tolist() == [1.0] * 12
  assert mask[1].tolist() == [0.0] * 9 + [1.0] * 3


def test_running_normalization_uses_valid_samples_only():
  head = AuxStateHead(16, TERMS)
  obs = torch.randn(1000, 13) * 3.0 + 2.0
  obs[:, 12] = 1.0
  obs[:500, 0] = 1e6  # Masked out below.
  obs[:500, 12] = 0.0
  head.update_normalization(obs[:400])
  head.update_normalization(obs[400:])
  valid = obs[500:]
  assert torch.allclose(head.target_mean[:9], valid[:, :9].mean(0), atol=1e-3)
  assert torch.allclose(head.target_var[:9], valid[:, :9].var(0, unbiased=False), rtol=1e-3)
  assert torch.allclose(head.target_mean[9:], obs[:, 9:12].mean(0), atol=1e-3)


def test_gradient_reaches_trunk_and_head_not_in_policy():
  policy = _policy()
  head = AuxStateHead(actor_feature_dim(policy), TERMS)
  # A trained head (the fresh head is zero, see the next test).
  torch.nn.init.normal_(head.linear.weight, std=0.1)
  obs = torch.randn(64, 10)
  aux = torch.randn(64, 13)
  aux[:, 12] = 1.0
  loss, parts = head.loss(actor_features(policy, obs), aux)
  assert set(parts) == {"ball_pos_b", "ball_pos_future_b", "ball_lin_vel_b", "base_lin_vel"}
  loss.backward()
  assert policy.actor[0].weight.grad is not None and policy.actor[0].weight.grad.abs().sum() > 0
  # The output layer is not in the aux path.
  assert policy.actor[-1].weight.grad is None
  assert policy.critic[0].weight.grad is None
  # The deployed policy state does not contain the head.
  assert not any("linear" in k or "target_" in k for k in policy.state_dict())


def test_fresh_head_sends_no_gradient_into_trunk():
  policy = _policy()
  head = AuxStateHead(actor_feature_dim(policy), TERMS)
  aux = torch.randn(64, 13)
  aux[:, 12] = 1.0
  loss, _ = head.loss(actor_features(policy, torch.randn(64, 10) * 100.0), aux)
  loss.backward()
  # Loss of a zero prediction on unnormalized stats (mean 0, var 1) is about 1.
  assert loss.item() < 5.0
  assert policy.actor[0].weight.grad.abs().sum() == 0
  assert head.linear.weight.grad.abs().sum() > 0


def test_fully_masked_batch_gives_zero_ball_loss():
  head = AuxStateHead(16, TERMS)
  aux = torch.randn(8, 13)
  aux[:, 12] = 0.0
  _, parts = head.loss(torch.randn(8, 16), aux)
  assert parts["ball_pos_b"].item() == 0.0
  assert parts["base_lin_vel"].item() > 0.0


if __name__ == "__main__":
  # pytest is not in the venv: run the tests as a plain script.
  for _name, _fn in list(globals().items()):
    if _name.startswith("test_") and callable(_fn):
      _fn()
      print(f"{_name}: ok")
