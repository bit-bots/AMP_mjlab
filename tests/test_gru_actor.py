"""Unit tests for the GRU actor and its sequence mini-batches (CPU, no simulator).

Run: PYTHONPATH=. .venv/bin/python tests/test_gru_actor.py (or with pytest)
"""

import torch

from rsl_rl.modules import ActorCriticGRU
from rsl_rl.storage import RolloutStorage
from src.tasks.amp_loco.config.piplus.kick_symmetry import KICK_ACTOR_OBS_DIM, mirror_kick_actor_obs

T, N, D, C, A = 24, 12, KICK_ACTOR_OBS_DIM, 7, 20


def make_policy(mirror=True):
  policy = ActorCriticGRU(D, C, A, rnn_hidden_dim=32, trunk_dim=24, actor_hidden_dims=[16], critic_hidden_dims=[8])
  with torch.no_grad():
    policy.initial_state.normal_()
  if mirror:
    policy.mirror_obs_fn = mirror_kick_actor_obs
  return policy


def rollout(policy, storage, done_prob):
  storage.clear()
  obs_all, state_mirror = [], []
  with torch.inference_mode():
    for step in range(T):
      if step == 0:
        storage.set_sequence_start(*policy.sequence_start(N))
      obs = torch.randn(N, D)
      tr = RolloutStorage.Transition()
      tr.actions = policy.act(obs)
      tr.values = policy.evaluate(torch.zeros(N, C))
      tr.actions_log_prob = policy.get_actions_log_prob(tr.actions)
      tr.action_mean, tr.action_sigma = policy.action_mean, policy.action_std
      tr.observations, tr.privileged_observations = obs, torch.zeros(N, C)
      tr.rewards = torch.zeros(N)
      tr.dones = (torch.rand(N) < done_prob).long()
      storage.add_transitions(tr)
      if policy.mirror_obs_fn is not None:
        state_mirror.append(policy._state[1].clone())
      policy.reset(tr.dones)
      obs_all.append(obs)
  return torch.stack(obs_all), state_mirror


def make_storage():
  s = RolloutStorage("rl", N, T, [D], [C], [A])
  s.advantages = torch.zeros(T, N, 1)
  return s


def test_update_pass_reproduces_the_rollout():
  """Also with resets, in the second rollout (carried state) and shuffled envs."""
  torch.manual_seed(0)
  for done_prob in (0.0, 0.1, 0.6):
    policy, storage = make_policy(), make_storage()
    for _ in range(3):
      rollout(policy, storage, done_prob)
      seen = 0
      for batch in storage.sequence_mini_batch_generator(3, 1):
        obs, old_mu, seq = batch[0], batch[7], batch[9][0]
        policy.act(obs, hidden_states=seq)
        assert torch.allclose(policy.action_mean, old_mu, atol=1e-5)
        assert torch.equal(obs, storage.observations.flatten(0, 1)[storage.last_batch_idx])
        seen += len(obs)
      assert seen == T * N


def test_mirrored_half_follows_the_mirrored_past():
  torch.manual_seed(1)
  policy, storage = make_policy(), make_storage()
  for _ in range(2):
    obs_all, _ = rollout(policy, storage, 0.08)
  # Reference: an independent policy pass on the mirrored observations.
  batch = next(storage.sequence_mini_batch_generator(1, 1))
  obs, seq = batch[0], batch[9][0]
  policy.act(torch.cat([obs, mirror_kick_actor_obs(obs)]), hidden_states=seq)
  mirrored = policy.action_mean[T * N :].view(T, N, A)
  envs = storage.last_batch_idx[:N]
  state = storage.sequence_start_state[1][envs]  # state before the present rollout
  for t in range(T):
    mu, state = policy.inference_step(mirror_kick_actor_obs(obs_all[t][envs]), state)
    assert torch.allclose(mu, mirrored[t], atol=1e-5)
    state = torch.where(storage.dones[t][envs] > 0, policy.start_state(), state)


def test_gradient_reaches_the_learned_start_vector_and_the_past():
  torch.manual_seed(2)
  policy, storage = make_policy(False), make_storage()
  rollout(policy, storage, 0.0)
  batch = next(storage.sequence_mini_batch_generator(1, 1))
  obs = batch[0].clone().requires_grad_(True)
  policy.act(obs, hidden_states=batch[9][0])
  policy.action_mean.view(T, N, A)[-1].sum().backward()
  assert policy.initial_state.grad.abs().sum() > 0  # all envs are fresh at step 0
  assert obs.grad.view(T, N, D)[0].abs().sum() > 0  # step 0 has an effect on the last step
  # Third rollout without a reset: the gradient reaches the start of the context
  # (the last rollout), but not the learned vector.
  rollout(policy, storage, 0.0)
  rollout(policy, storage, 0.0)
  policy.zero_grad()
  batch = next(storage.sequence_mini_batch_generator(1, 1))
  seq = batch[9][0]
  seq.context_obs = seq.context_obs.clone().requires_grad_(True)
  policy.act(batch[0], hidden_states=seq)
  policy.action_mean.view(T, N, A)[-1].sum().backward()
  assert seq.context_obs.shape[0] == T and seq.context_obs.grad[0].abs().sum() > 0
  assert policy.initial_state.grad is None or policy.initial_state.grad.abs().sum() == 0


def test_play_state_is_equal_to_the_rollout():
  torch.manual_seed(3)
  policy, storage = make_policy(), make_storage()
  obs_all, _ = rollout(policy, storage, 0.1)
  with torch.inference_mode():
    for t in range(T):
      assert torch.allclose(policy.act_inference(obs_all[t]), storage.mu[t], atol=1e-5)
      policy.reset(storage.dones[t])


if __name__ == "__main__":
  for name, fn in list(globals().items()):
    if name.startswith("test_"):
      fn()
      print("ok", name)
