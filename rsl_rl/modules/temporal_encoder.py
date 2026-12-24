"""History encoder for the ball observation of the actor.

The actor observation is flat. One term (the ball position) has a long
history of ``num_steps`` steps with ``step_dim`` values each, oldest step
first: ``[step_0, step_1, ..., step_{num_steps-1}]``. The other terms have a
short history and stay as they are.

``BallHistoryEncoder`` is the first module of the actor. It cuts the ball
block out of the flat observation and encodes it with
``TemporalTransformerEncoder``. Its output is the other observation values
(unchanged), the ball token (d_model values) and the raw newest ball step.
The MLP of the actor gets this output.

``TemporalTransformerEncoder`` cuts the history into patches of ``patch_len``
consecutive steps (one token for each patch). It embeds each patch with a
shared linear layer, adds a learned position embedding, and applies
pre-LayerNorm transformer blocks. The read-out is the token of the newest
patch, after a LayerNorm.

The blocks use only plain torch operations (Linear, LayerNorm, matmul,
softmax). Thus the ONNX export (opset 18) needs no custom kernels.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from rsl_rl.utils import resolve_nn_activation

# Encoder types that ``build_history_encoder`` knows. "mlp" means no encoder:
# the actor is the dense MLP on the flat observation.
HISTORY_ENCODER_TYPES = ("mlp", "ball_transformer")
# Std of the normal init of the position embedding (as in GPT-2 and ViT).
POS_EMBED_INIT_STD = 0.02


class _SelfAttention(nn.Module):
    """Multi-head self-attention with plain torch operations."""

    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model {d_model} is not divisible by num_heads {num_heads}.")
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor, newest_only: bool) -> torch.Tensor:
        """Attend over all tokens of ``x`` (B, T, D).

        If ``newest_only`` is True, only the newest token makes a query. The
        output is then (B, 1, D). This saves memory in the last block, because
        the read-out uses only the newest token.
        """
        b, t, d = x.shape
        qkv = self.qkv(x).reshape(b, t, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)  # each (B, H, T, hd)
        if newest_only:
            q = q[:, :, -1:, :]
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        weights = torch.softmax(scores, dim=-1)
        y = torch.matmul(weights, v)  # (B, H, Tq, hd)
        y = y.transpose(1, 2).reshape(b, y.shape[2], d)
        return self.out(y)


class _TransformerBlock(nn.Module):
    """Pre-LayerNorm transformer encoder block."""

    def __init__(self, d_model: int, num_heads: int, ffn_dim: int, activation: str):
        super().__init__()
        self.norm_attn = nn.LayerNorm(d_model)
        self.attn = _SelfAttention(d_model, num_heads)
        self.norm_ffn = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            resolve_nn_activation(activation),
            nn.Linear(ffn_dim, d_model),
        )

    def forward(self, x: torch.Tensor, newest_only: bool = False) -> torch.Tensor:
        residual = x[:, -1:, :] if newest_only else x
        x = residual + self.attn(self.norm_attn(x), newest_only)
        return x + self.ffn(self.norm_ffn(x))


class TemporalTransformerEncoder(nn.Module):
    """Transformer encoder over one history of ``num_steps`` steps.

    Input: (B, num_steps * step_dim), oldest step first. Output: (B, d_model),
    the LayerNorm-ed token of the newest patch.
    """

    def __init__(
        self,
        num_steps: int,
        step_dim: int,
        d_model: int,
        num_heads: int,
        num_layers: int,
        ffn_dim: int,
        patch_len: int,
        activation: str = "elu",
    ):
        super().__init__()
        if num_steps < 1 or step_dim < 1 or num_layers < 1 or patch_len < 1:
            raise ValueError("num_steps, step_dim, num_layers and patch_len must be at least 1.")
        if num_steps % patch_len != 0:
            raise ValueError(f"num_steps {num_steps} is not divisible by patch_len {patch_len}.")
        self.num_steps = num_steps
        self.step_dim = step_dim
        self.patch_len = patch_len
        self.num_tokens = num_steps // patch_len
        self.out_features = d_model
        self.embed = nn.Sequential(nn.Linear(patch_len * step_dim, d_model), resolve_nn_activation(activation))
        self.pos_embed = nn.Parameter(torch.zeros(self.num_tokens, d_model))
        nn.init.normal_(self.pos_embed, std=POS_EMBED_INIT_STD)
        self.blocks = nn.ModuleList(
            _TransformerBlock(d_model, num_heads, ffn_dim, activation) for _ in range(num_layers)
        )
        self.norm_out = nn.LayerNorm(d_model)

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        # Oldest step first: patch i holds the steps i * patch_len ...
        # (i + 1) * patch_len - 1. The last patch holds the newest step.
        patches = history.reshape(-1, self.num_tokens, self.patch_len * self.step_dim)
        x = self.embed(patches) + self.pos_embed
        last = len(self.blocks) - 1
        for i, block in enumerate(self.blocks):
            x = block(x, newest_only=(i == last))
        return self.norm_out(x[:, -1, :])


class BallHistoryEncoder(nn.Module):
    """Encoder of the ball history block in the flat actor observation.

    Input: (B, num_obs), 2-D. The ball block is the columns
    ``ball_start ... ball_start + num_steps * step_dim - 1``.
    Output: (B, num_obs - num_steps * step_dim + d_model + step_dim):
    [other columns in their order, ball token, raw newest ball step].
    """

    def __init__(
        self,
        num_obs: int,
        ball_start: int,
        num_steps: int,
        step_dim: int,
        d_model: int,
        num_heads: int,
        num_layers: int,
        ffn_dim: int,
        patch_len: int,
        activation: str = "elu",
    ):
        super().__init__()
        self.ball_start = ball_start
        self.ball_stop = ball_start + num_steps * step_dim
        if ball_start < 0 or self.ball_stop > num_obs:
            raise ValueError(
                f"Ball block {ball_start}..{self.ball_stop} is not inside the {num_obs} actor observations."
            )
        self.step_dim = step_dim
        # The ONNX export reads ``policy.actor[0].in_features`` for the size
        # of the dummy input. The encoder is ``actor[0]``, so it has the same
        # two attributes as an nn.Linear.
        self.in_features = num_obs
        self.out_features = num_obs - num_steps * step_dim + d_model + step_dim
        self.transformer = TemporalTransformerEncoder(
            num_steps, step_dim, d_model, num_heads, num_layers, ffn_dim, patch_len, activation
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        ball = obs[:, self.ball_start : self.ball_stop]
        newest = ball[:, -self.step_dim :]
        token = self.transformer(ball)
        return torch.cat([obs[:, : self.ball_start], obs[:, self.ball_stop :], token, newest], dim=-1)


def build_history_encoder(cfg: dict, num_obs: int, activation: str) -> nn.Module | None:
    """Make the history encoder of the actor from its config dict.

    Returns None for the type "mlp" (no encoder). The config keys are the
    fields of ``ActorHistoryEncoderCfg`` in the task rl cfg.
    """
    cfg = dict(cfg)
    encoder_type = cfg.pop("type", "mlp")
    if encoder_type not in HISTORY_ENCODER_TYPES:
        raise ValueError(f"Unknown history encoder type '{encoder_type}'. Use one of {HISTORY_ENCODER_TYPES}.")
    if encoder_type == "mlp":
        return None
    expected_obs = int(cfg.pop("num_obs"))
    if expected_obs != num_obs:
        raise ValueError(f"History encoder expects {expected_obs} actor observations, but the actor gets {num_obs}.")
    encoder = BallHistoryEncoder(
        num_obs=num_obs,
        ball_start=int(cfg.pop("ball_start")),
        num_steps=int(cfg.pop("num_steps")),
        step_dim=int(cfg.pop("step_dim")),
        d_model=int(cfg.pop("d_model")),
        num_heads=int(cfg.pop("num_heads")),
        num_layers=int(cfg.pop("num_layers")),
        ffn_dim=int(cfg.pop("ffn_dim")),
        patch_len=int(cfg.pop("patch_len")),
        activation=activation,
    )
    if cfg:
        raise ValueError(f"Unknown history encoder config keys: {sorted(cfg)}.")
    return encoder
