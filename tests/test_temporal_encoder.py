"""Unit tests for the ball history encoder of the kick actor (CPU, no simulator).

Run: PYTHONPATH=. .venv/bin/python tests/test_temporal_encoder.py (or with pytest)

The ONNX test needs onnxruntime. If it is not installed, the test is skipped.
"""

import os
import tempfile
from dataclasses import asdict

import torch

from rsl_rl.modules import ActorCritic
from rsl_rl.modules.aux_head import AuxStateHead, actor_feature_dim, actor_features
from rsl_rl.modules.temporal_encoder import BallHistoryEncoder
from rsl_rl.runners.amp_on_policy_runner import _migrate_train_cfg
from src.tasks.amp_loco.config.piplus.kick_env_cfg import BALL_HISTORY_TERM
from src.tasks.amp_loco.config.piplus.kick_symmetry import KICK_ACTOR_OBS_DIM, actor_term_slice
from src.tasks.amp_loco.config.piplus.rl_cfg import (
  ActorHistoryEncoderCfg,
  piplus_amp_kick_ppo_symmetric_runner_cfg,
)

NUM_OBS = KICK_ACTOR_OBS_DIM
BALL_START, BALL_STEPS, BALL_DIM = actor_term_slice(BALL_HISTORY_TERM)
BALL_STOP = BALL_START + BALL_STEPS * BALL_DIM
NUM_CRITIC_OBS = 788
NUM_ACTIONS = 20
HIDDEN = [512, 256, 128]


def _policy(encoder_cfg=None):
  torch.manual_seed(0)
  return ActorCritic(
    NUM_OBS, NUM_CRITIC_OBS, NUM_ACTIONS, actor_hidden_dims=HIDDEN, critic_hidden_dims=HIDDEN,
    init_noise_std=2.0,
    actor_history_encoder=encoder_cfg if encoder_cfg is not None else asdict(ActorHistoryEncoderCfg()),
  )


def _count(module):
  return sum(p.numel() for p in module.parameters())


def _action_change(policy, obs, cols, delta):
  changed = obs.clone()
  changed[:, cols] += delta
  with torch.no_grad():
    return (policy.act_inference(changed) - policy.act_inference(obs)).abs().mean().item()


def test_layout():
  print(f"  actor obs {NUM_OBS}, ball block columns {BALL_START}..{BALL_STOP - 1} ({BALL_STEPS} x {BALL_DIM})")
  assert NUM_OBS == 4 * (3 + 3 + 20 + 20 + 20 + 2 + 1) + BALL_STEPS * BALL_DIM
  assert BALL_START == 4 * (3 + 3 + 20 + 20 + 20)


def test_shapes_and_structure():
  policy = _policy()
  enc = policy.actor[0]
  assert isinstance(enc, BallHistoryEncoder)
  assert isinstance(policy.actor[-1], torch.nn.Linear)
  assert enc.in_features == NUM_OBS
  assert policy.actor[1].in_features == enc.out_features == NUM_OBS - BALL_STEPS * BALL_DIM + 64 + BALL_DIM
  obs = torch.randn(7, NUM_OBS)
  assert enc(obs).shape == (7, enc.out_features)
  assert policy.act_inference(obs).shape == (7, NUM_ACTIONS)
  assert actor_features(policy, obs).shape == (7, HIDDEN[-1])
  assert actor_feature_dim(policy) == HIDDEN[-1]
  # The critic stays a dense MLP on its own input.
  assert isinstance(policy.critic[0], torch.nn.Linear) and policy.critic[0].in_features == NUM_CRITIC_OBS
  assert torch.allclose(policy.std, torch.full((NUM_ACTIONS,), 2.0))


def test_encoder_output_columns():
  """The other columns pass unchanged, the newest ball step is the last 3."""
  enc = _policy().actor[0]
  obs = torch.randn(5, NUM_OBS)
  out = enc(obs)
  other = torch.cat([obs[:, :BALL_START], obs[:, BALL_STOP:]], dim=-1)
  assert torch.equal(out[:, : other.shape[1]], other)
  assert torch.equal(out[:, -BALL_DIM:], obs[:, BALL_STOP - BALL_DIM : BALL_STOP])


def test_gradient_reaches_every_encoder_parameter():
  policy = _policy()
  obs = torch.randn(32, NUM_OBS)
  policy.act_inference(obs).pow(2).sum().backward()
  for name, p in policy.actor[0].named_parameters():
    assert p.grad is not None, name
    assert p.grad.abs().sum() > 0, name


def test_ball_block_columns():
  policy = _policy()
  policy.eval()
  obs = torch.randn(64, NUM_OBS)
  ball_dim = BALL_STEPS * BALL_DIM
  d_ball = _action_change(policy, obs, slice(BALL_START, BALL_STOP), torch.randn(64, ball_dim))
  oldest = slice(BALL_START, BALL_START + BALL_DIM)
  d_oldest = _action_change(policy, obs, oldest, torch.randn(64, BALL_DIM))
  newest = slice(BALL_STOP - BALL_DIM, BALL_STOP)
  d_newest = _action_change(policy, obs, newest, torch.randn(64, BALL_DIM))
  d_before = _action_change(policy, obs, slice(0, BALL_START), torch.randn(64, BALL_START))
  d_after = _action_change(policy, obs, slice(BALL_STOP, NUM_OBS), torch.randn(64, NUM_OBS - BALL_STOP))
  print(
    f"  mean |d action|: whole ball block {d_ball:.4f}, oldest ball step {d_oldest:.4f}, "
    f"newest ball step {d_newest:.4f}, terms before the ball {d_before:.4f}, terms after the ball {d_after:.4f}"
  )
  assert d_ball > 0 and d_before > 0 and d_after > 0
  assert 0 < d_oldest < d_newest
  # The encoder sees only the ball block: a change of the ball block does not
  # change the other columns of its output.
  enc = policy.actor[0]
  changed = obs.clone()
  changed[:, BALL_START:BALL_STOP] += 1.0
  n_other = NUM_OBS - ball_dim
  assert torch.equal(enc(changed)[:, :n_other], enc(obs)[:, :n_other])


def test_parameter_counts():
  policy = _policy()
  dense = _policy({"type": "mlp"})
  enc = _count(policy.actor[0])
  head = _count(policy.actor[1:])
  print(f"  ball encoder {enc}, MLP head {head} (first layer {_count(policy.actor[1])}), actor {enc + head}")
  print(f"  dense actor on {NUM_OBS} inputs: {_count(dense.actor)} (first layer {_count(dense.actor[0])})")
  assert enc < 100_000


def test_aux_head_on_encoder_actor():
  policy = _policy()
  head = AuxStateHead(actor_feature_dim(policy), [("ball_lin_vel_b", 3), ("ball_valid", 1)])
  torch.nn.init.normal_(head.linear.weight, std=0.1)
  obs = torch.randn(16, NUM_OBS)
  aux = torch.randn(16, 4)
  aux[:, 3] = 1.0
  loss, _ = head.loss(actor_features(policy, obs), aux)
  loss.backward()
  assert policy.actor[0].transformer.embed[0].weight.grad.abs().sum() > 0
  assert policy.actor[-1].weight.grad is None


def test_state_dict_round_trip():
  a, b = _policy(), _policy()
  for p in b.parameters():
    torch.nn.init.normal_(p)
  b.load_state_dict(a.state_dict())
  obs = torch.randn(4, NUM_OBS)
  assert torch.equal(a.act_inference(obs), b.act_inference(obs))


def test_wrong_obs_size_is_an_error():
  cfg = asdict(ActorHistoryEncoderCfg())
  try:
    ActorCritic(NUM_OBS + 1, NUM_CRITIC_OBS, NUM_ACTIONS, actor_history_encoder=cfg)
  except ValueError:
    return
  raise AssertionError("A wrong actor observation size must raise ValueError.")


def test_task_cfg_builds_encoder():
  train_cfg = asdict(piplus_amp_kick_ppo_symmetric_runner_cfg())
  _migrate_train_cfg(train_cfg)
  policy_cfg = dict(train_cfg["policy"])
  policy_cfg.pop("class_name")
  policy = ActorCritic(NUM_OBS, NUM_CRITIC_OBS, NUM_ACTIONS, **policy_cfg)
  assert isinstance(policy.actor[0], BallHistoryEncoder)
  assert policy.std.detach()[0].item() == 2.0


def test_onnx_matches_torch():
  """Export with the runner export method (with the obs normalizer) and
  compare onnxruntime with torch."""
  try:
    import onnxruntime as ort
  except ImportError:
    print("  SKIP: onnxruntime is not installed")
    return
  from types import SimpleNamespace

  from rsl_rl.modules import EmpiricalNormalization
  from src.tasks.amp_loco.rl.runner import AMPOnPolicyRunner

  policy = _policy()
  normalizer = EmpiricalNormalization(shape=[NUM_OBS])
  normalizer.train()
  normalizer(torch.randn(4096, NUM_OBS) * 2.0 + 0.5)
  runner = SimpleNamespace(
    alg=SimpleNamespace(policy=policy), empirical_normalization=True, obs_normalizer=normalizer, device="cpu"
  )
  with tempfile.TemporaryDirectory() as tmp:
    AMPOnPolicyRunner._export_policy_to_onnx(runner, tmp, "policy.onnx")
    path = os.path.join(tmp, "policy.onnx")
    assert not os.path.exists(path + ".data")
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    inp, out = sess.get_inputs()[0], sess.get_outputs()[0]
    print(f"  ONNX input {inp.name} {inp.shape}, output {out.name} {out.shape}, {os.path.getsize(path)} bytes")
    assert inp.name == "obs" and out.name == "actions"
    assert inp.shape[1] == NUM_OBS and out.shape[1] == NUM_ACTIONS
    for batch in (1, 256):
      obs = torch.randn(batch, NUM_OBS) * 3.0
      with torch.no_grad():
        ref = policy.act_inference(normalizer(obs)).numpy()
      got = sess.run(None, {"obs": obs.numpy()})[0]
      diff = abs(ref - got).max()
      print(f"  ONNX vs torch max abs diff {diff:.2e} (batch {batch})")
      assert got.shape == (batch, NUM_ACTIONS)
      assert diff < 1e-4


if __name__ == "__main__":
  for name, fn in list(globals().items()):
    if name.startswith("test_") and callable(fn):
      print(name)
      fn()
  print("all tests passed")
