import os
import inspect

import torch
import wandb

from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.exporter_utils import (
  attach_metadata_to_onnx,
  get_base_metadata,
)
from rsl_rl.runners.amp_on_policy_runner import AmpOnPolicyRunner

# Batch size of the dummy input of the ONNX export. The exporter
# (torch.export) sets a dimension of size 1 to a constant. Then a reshape in
# the model (for example in the temporal encoder of the actor) gets a fixed
# batch of 1, and the ONNX model fails for other batch sizes. A batch of 2
# keeps the batch dimension dynamic.
ONNX_EXPORT_DUMMY_BATCH = 2


class _OnnxPolicyWrapper(torch.nn.Module):
  """Thin wrapper that exposes ``act_inference`` as ``forward`` for ONNX export.
  
  Includes the obs normalizer so the exported ONNX model expects raw observations
  and C++ deployment does not need to implement normalization separately.
  """

  def __init__(self, actor_critic, obs_normalizer=None):
    super().__init__()
    self.actor_critic = actor_critic
    self.obs_normalizer = obs_normalizer

  def forward(self, obs):
    if self.obs_normalizer is not None:
      obs = self.obs_normalizer(obs)
    return self.actor_critic.act_inference(obs)


class _OnnxGruPolicyWrapper(torch.nn.Module):
  """One step of the GRU actor. Inputs: raw obs (N, D), state_in (N, H).
  Outputs: actions, state_out, state_init. At the start of an episode, give
  state_init as state_in. After that, give the last state_out."""

  def __init__(self, actor_critic, obs_normalizer=None):
    super().__init__()
    self.actor_critic = actor_critic
    self.obs_normalizer = obs_normalizer

  def forward(self, obs, state_in):
    if self.obs_normalizer is not None:
      obs = self.obs_normalizer(obs)
    actions, state_out = self.actor_critic.inference_step(obs, state_in)
    return actions, state_out, self.actor_critic.start_state().expand_as(state_in)


def _onnx_export_kwargs_single_file() -> dict:
  """Build kwargs that request single-file ONNX export across torch versions."""
  try:
    params = inspect.signature(torch.onnx.export).parameters
  except (TypeError, ValueError):
    return {}

  if "external_data" in params:
    return {"external_data": False}
  if "use_external_data_format" in params:
    return {"use_external_data_format": False}
  return {}


def _inline_external_onnx_data(onnx_path: str) -> None:
  """Merge external tensor data back into a single ONNX file if needed."""
  data_path = f"{onnx_path}.data"
  if not os.path.exists(data_path):
    return

  try:
    import onnx

    model = onnx.load(onnx_path, load_external_data=True)
    onnx.save_model(model, onnx_path, save_as_external_data=False)
    if os.path.exists(data_path):
      os.remove(data_path)
    print(f"[INFO]: Inlined external ONNX data into single file: {onnx_path}")
  except Exception as exc:
    print(f"[WARN]: Failed to inline ONNX external data for {onnx_path}: {exc}")


class AMPOnPolicyRunner(AmpOnPolicyRunner):
  env: RslRlVecEnvWrapper

  def _export_policy_to_onnx(self, path: str, filename: str = "policy.onnx"):
    """Export the actor network to ONNX using the local ActorCritic model.
    
    The exported model includes the obs normalizer (if empirical_normalization
    is enabled) so that the ONNX model expects raw observations directly.
    """
    policy = self.alg.policy
    was_training = policy.training
    # Include normalizer in the ONNX model if empirical normalization is used
    obs_normalizer = None
    if self.empirical_normalization:
      obs_normalizer = self.obs_normalizer
      obs_normalizer.to("cpu")
      obs_normalizer.eval()
    is_gru = policy.is_sequence
    wrapper = (_OnnxGruPolicyWrapper if is_gru else _OnnxPolicyWrapper)(policy, obs_normalizer)
    wrapper.to("cpu")
    wrapper.eval()
    if is_gru:
      dummy_input = (
        torch.zeros(ONNX_EXPORT_DUMMY_BATCH, policy.num_actor_obs),
        torch.zeros(ONNX_EXPORT_DUMMY_BATCH, policy.rnn.hidden_size),
      )
      inputs, outputs = ["obs", "state_in"], ["actions", "state_out", "state_init"]
    else:
      dummy_input = torch.zeros(ONNX_EXPORT_DUMMY_BATCH, policy.actor[0].in_features)
      inputs, outputs = ["obs"], ["actions"]
    os.makedirs(path, exist_ok=True)
    torch.onnx.export(
      wrapper,
      dummy_input,
      os.path.join(path, filename),
      export_params=True,
      opset_version=18,
      input_names=inputs,
      output_names=outputs,
      dynamic_axes={name: {0: "batch"} for name in inputs + outputs},
      **_onnx_export_kwargs_single_file(),
    )
    _inline_external_onnx_data(os.path.join(path, filename))
    # Back to the training device and mode. eval() above also stops the running
    # statistics of the normalizer. Without this, they froze at the first save.
    policy.to(self.device)
    policy.train(was_training)
    if obs_normalizer is not None:
      obs_normalizer.to(self.device)
      obs_normalizer.train(was_training)

  def save(self, path: str, infos=None):
    # super().save() uploads the raw .pt checkpoint to wandb via
    # self.writer.save_model() when logger_type=="wandb" -- suppress just
    # that upload (checkpoint still saved locally via torch.save inside
    # super().save()) by temporarily no-opping it, so it doesn't affect the
    # ONNX-export upload below or any other wandb logging (metrics, etc.).
    if self.logger_type == "wandb" and self.writer is not None:
      _orig_save_model = self.writer.save_model
      self.writer.save_model = lambda *a, **k: None
      try:
        super().save(path, infos)
      finally:
        self.writer.save_model = _orig_save_model
    else:
      super().save(path, infos)
    policy_path = path.split("model")[0]
    filename = "policy.onnx"
    self._export_policy_to_onnx(policy_path, filename)
    run_name: str = (
      wandb.run.name if self.logger_type == "wandb" and wandb.run else "local"
    )  # type: ignore[assignment]
    onnx_path = os.path.join(policy_path, filename)
    metadata = get_base_metadata(self.env.unwrapped, run_name)
    attach_metadata_to_onnx(onnx_path, metadata)
    _inline_external_onnx_data(onnx_path)
    if self.logger_type in ["wandb"]:
      wandb.save(policy_path + filename, base_path=os.path.dirname(policy_path))
