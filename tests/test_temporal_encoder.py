"""Unit tests for the temporal transformer encoder of the actor (CPU, no simulator).

Run: PYTHONPATH=. .venv/bin/python tests/test_temporal_encoder.py (or with pytest)

The ONNX test needs onnxruntime. If it is not installed, the test is skipped.
"""

import os
import tempfile

import torch

from rsl_rl.modules import ActorCritic
from rsl_rl.modules.aux_head import AuxStateHead, actor_feature_dim, actor_features
from rsl_rl.modules.temporal_encoder import TemporalTransformerEncoder
from rsl_rl.runners.amp_on_policy_runner import _migrate_train_cfg
from src.tasks.amp_loco.config.piplus.kick_env_cfg import ACTOR_HISTORY_STEPS
from src.tasks.amp_loco.config.piplus.rl_cfg import (
  KICK_ACTOR_STEP_DIM,
  piplus_amp_kick_ppo_symmetric_runner_cfg,
)

NUM_STEPS = ACTOR_HISTORY_STEPS
STEP_DIM = KICK_ACTOR_STEP_DIM
NUM_OBS = NUM_STEPS * STEP_DIM
NUM_CRITIC_OBS = 788
NUM_ACTIONS = 20
HIDDEN = [512, 256, 128]


def _encoder_cfg():
  return {
    "type": "transformer", "num_steps": NUM_STEPS, "step_dim": STEP_DIM,
    "d_model": 64, "num_heads": 4, "num_layers": 2, "ffn_dim": 128, "patch_len": 5,
  }


def _policy(encoder_cfg=None):
  torch.manual_seed(0)
  return ActorCritic(
    NUM_OBS, NUM_CRITIC_OBS, NUM_ACTIONS, actor_hidden_dims=HIDDEN, critic_hidden_dims=HIDDEN,
    init_noise_std=2.0, actor_history_encoder=encoder_cfg if encoder_cfg is not None else _encoder_cfg(),
  )


def _count(module):
  return sum(p.numel() for p in module.parameters())


def test_shapes_and_structure():
  policy = _policy()
  assert isinstance(policy.actor[0], TemporalTransformerEncoder)
  assert isinstance(policy.actor[-1], torch.nn.Linear)
  assert policy.actor[0].in_features == NUM_OBS
  assert policy.actor[1].in_features == 64 + STEP_DIM
  obs = torch.randn(7, NUM_OBS)
  assert policy.act_inference(obs).shape == (7, NUM_ACTIONS)
  assert actor_features(policy, obs).shape == (7, HIDDEN[-1])
  assert actor_feature_dim(policy) == HIDDEN[-1]
  # The critic stays a dense MLP on its own input.
  assert isinstance(policy.critic[0], torch.nn.Linear) and policy.critic[0].in_features == NUM_CRITIC_OBS
  assert torch.allclose(policy.std, torch.full((NUM_ACTIONS,), 2.0))


def test_gradient_reaches_every_encoder_parameter():
  policy = _policy()
  # A random position embedding and LayerNorm gains, so that no gradient is
  # zero by symmetry of the init.
  obs = torch.randn(32, NUM_OBS)
  policy.act_inference(obs).pow(2).sum().backward()
  for name, p in policy.actor[0].named_parameters():
    assert p.grad is not None, name
    assert p.grad.abs().sum() > 0, name


def test_newest_frame_dominates():
  policy = _policy()
  policy.eval()
  obs = torch.randn(64, NUM_OBS)
  base = policy.act_inference(obs)
  delta = torch.randn(64, STEP_DIM)
  oldest = obs.clone()
  oldest[:, :STEP_DIM] += delta
  newest = obs.clone()
  newest[:, -STEP_DIM:] += delta
  d_oldest = (policy.act_inference(oldest) - base).abs().mean().item()
  d_newest = (policy.act_inference(newest) - base).abs().mean().item()
  print(f"  mean |d action|: oldest frame changed {d_oldest:.4f}, newest frame changed {d_newest:.4f}")
  assert d_oldest > 0
  assert d_newest > d_oldest


def test_parameter_counts():
  policy = _policy()
  dense = _policy({"type": "mlp"})
  enc = _count(policy.actor[0])
  head = _count(policy.actor[1:])
  dense_first = _count(dense.actor[0])
  print(f"  encoder {enc}, MLP head {head} (first layer {_count(policy.actor[1])}), actor {enc + head}")
  print(f"  dense actor {_count(dense.actor)} (first layer 3600x512: {dense_first})")
  assert dense_first == NUM_OBS * HIDDEN[0] + HIDDEN[0]
  assert enc + _count(policy.actor[1]) < dense_first / 10


def test_aux_head_on_encoder_actor():
  policy = _policy()
  head = AuxStateHead(actor_feature_dim(policy), [("ball_lin_vel_b", 3), ("ball_valid", 1)])
  torch.nn.init.normal_(head.linear.weight, std=0.1)
  obs = torch.randn(16, NUM_OBS)
  aux = torch.randn(16, 4)
  aux[:, 3] = 1.0
  loss, _ = head.loss(actor_features(policy, obs), aux)
  loss.backward()
  assert policy.actor[0].embed[0].weight.grad.abs().sum() > 0
  assert policy.actor[-1].weight.grad is None


def test_state_dict_round_trip():
  a, b = _policy(), _policy()
  for p in b.parameters():
    torch.nn.init.normal_(p)
  b.load_state_dict(a.state_dict())
  obs = torch.randn(4, NUM_OBS)
  assert torch.equal(a.act_inference(obs), b.act_inference(obs))


def test_task_cfg_builds_encoder():
  from dataclasses import asdict

  train_cfg = asdict(piplus_amp_kick_ppo_symmetric_runner_cfg())
  _migrate_train_cfg(train_cfg)
  policy_cfg = dict(train_cfg["policy"])
  policy_cfg.pop("class_name")
  policy = ActorCritic(NUM_OBS, NUM_CRITIC_OBS, NUM_ACTIONS, **policy_cfg)
  assert isinstance(policy.actor[0], TemporalTransformerEncoder)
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
