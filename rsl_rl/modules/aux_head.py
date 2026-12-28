"""Auxiliary state head for training only.

The head is a linear layer on the features of the last hidden layer of the
actor. It predicts privileged ground-truth state (for example the present ball
position, which the actor sees only with noise and delay). Its MSE loss goes
into the PPO loss, and the gradient flows into the actor trunk. This trains
the trunk to hold the true present state.

The head is NOT part of the policy. It is a separate module of the algorithm,
so ``ActorCritic.state_dict()``, the ONNX export and the play scripts do not
contain it. The runner saves it under its own checkpoint key.

Target layout: the env gives one concatenated observation group (no history).
``term_dims`` is the list of (term name, dim) of that group, in order. A term
with the name ``<prefix>valid`` (dim 1) is a mask (1 = valid). It applies to
each other term whose name starts with ``<prefix>``. Terms without such a mask
are always valid. Example: "ball_valid" masks "ball_pos_b" and
"ball_lin_vel_b", but not "base_lin_vel".
"""

from __future__ import annotations

import torch
import torch.nn as nn

MASK_SUFFIX = "valid"


class SensorResidual:
    """Changes targets that the robot also senses into corrections.

    For such a term the target is (true value - present sensor value). Then a
    prediction of zero is as good as the sensor, and the normalization scales the
    loss with the size of the sensor error and not with the range of the value.

    ``terms``: name, slice in the aux observation, slice in the raw actor
    observation, tanh scale (0: none; s: the sensor value is s * tanh(x / s)).
    """

    def __init__(self, terms: list[tuple[str, slice, slice, float]]):
        self.terms = terms

    @staticmethod
    def _sensor(obs: torch.Tensor, columns: slice, scale: float) -> torch.Tensor:
        value = obs[..., columns]
        if scale > 0.0:
            value = scale * torch.atanh((value / scale).clamp(-0.99999, 0.99999))
        return value

    def to_correction(self, aux_obs: torch.Tensor, raw_obs: torch.Tensor) -> torch.Tensor:
        out = aux_obs.clone()
        for _, target, sensor, scale in self.terms:
            out[..., target] -= self._sensor(raw_obs, sensor, scale)
        return out

    def to_value(self, name: str, correction: torch.Tensor, raw_obs: torch.Tensor) -> torch.Tensor:
        """True value from the predicted correction of one term (other terms: no change)."""
        for term, _, sensor, scale in self.terms:
            if term == name:
                return correction + self._sensor(raw_obs, sensor, scale)
        return correction


class AuxStateHead(nn.Module):
    """Linear head with per-dimension running normalization of the targets."""

    def __init__(
        self,
        num_features: int,
        term_dims: list[tuple[str, int]],
        min_std: float = 1e-2,
        term_weights: dict[str, float] | None = None,
    ):
        super().__init__()
        self.term_weights = dict(term_weights or {})  # default weight 1
        self.term_dims = [(str(n), int(d)) for n, d in term_dims]
        # Column slices of the target and of the mask terms in the env group.
        self.target_terms: list[tuple[str, int, int]] = []
        mask_terms: dict[str, int] = {}
        start = 0
        for name, dim in self.term_dims:
            if name.endswith(MASK_SUFFIX):
                if dim != 1:
                    raise ValueError(f"Aux mask term '{name}' must have dim 1, got {dim}.")
                mask_terms[name[: -len(MASK_SUFFIX)]] = start
            else:
                self.target_terms.append((name, start, start + dim))
            start += dim
        self.input_dim = start
        # Mask column of each target term (-1: always valid).
        self.term_mask_col: list[int] = []
        for name, _, _ in self.target_terms:
            col = -1
            for prefix, mask_col in mask_terms.items():
                if prefix and name.startswith(prefix):
                    col = mask_col
            self.term_mask_col.append(col)
        self.target_dim = sum(e - s for _, s, e in self.target_terms)
        if self.target_dim == 0:
            raise ValueError("Aux observation group has no target terms.")

        self.linear = nn.Linear(num_features, self.target_dim)
        # Zero init: a fresh head predicts the target mean (loss about 1) and
        # sends no gradient into the actor trunk until it has learned. A random
        # init on the large features of a trained trunk gave a first aux loss
        # of about 6000 when a run resumed from a checkpoint without the head.
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)
        self.min_std = min_std
        # Running mean and variance per target dimension (valid samples only).
        self.register_buffer("target_mean", torch.zeros(self.target_dim))
        self.register_buffer("target_var", torch.ones(self.target_dim))
        self.register_buffer("target_count", torch.zeros(self.target_dim))

    def split(self, aux_obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Split a raw aux observation (N, input_dim) into the targets
        (N, target_dim) and the per-dimension mask (N, target_dim)."""
        if aux_obs.shape[-1] != self.input_dim:
            raise ValueError(f"Aux observation dim {aux_obs.shape[-1]} != expected {self.input_dim}.")
        targets, masks = [], []
        for (_, s, e), col in zip(self.target_terms, self.term_mask_col):
            targets.append(aux_obs[:, s:e])
            if col < 0:
                m = torch.ones_like(aux_obs[:, s:e])
            else:
                m = (aux_obs[:, col : col + 1] > 0.5).float().expand(-1, e - s)
            masks.append(m)
        return torch.cat(targets, dim=-1), torch.cat(masks, dim=-1)

    @torch.no_grad()
    def update_normalization(self, aux_obs: torch.Tensor) -> None:
        """Add the valid samples of a batch to the running mean and variance
        (parallel-variance formula, per dimension)."""
        targets, mask = self.split(aux_obs.reshape(-1, self.input_dim))
        n_b = mask.sum(dim=0)
        has = n_b > 0
        mean_b = (targets * mask).sum(dim=0) / n_b.clamp(min=1.0)
        var_b = (((targets - mean_b) ** 2) * mask).sum(dim=0) / n_b.clamp(min=1.0)
        n_a = self.target_count
        n = n_a + n_b
        delta = mean_b - self.target_mean
        new_mean = self.target_mean + delta * n_b / n.clamp(min=1.0)
        m2 = self.target_var * n_a + var_b * n_b + delta**2 * n_a * n_b / n.clamp(min=1.0)
        new_var = m2 / n.clamp(min=1.0)
        self.target_mean.copy_(torch.where(has, new_mean, self.target_mean))
        self.target_var.copy_(torch.where(has, new_var, self.target_var))
        self.target_count.copy_(n)

    def normalize(self, targets: torch.Tensor) -> torch.Tensor:
        std = torch.sqrt(self.target_var).clamp(min=self.min_std)
        return (targets - self.target_mean) / std

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Predicted NORMALIZED targets."""
        return self.linear(features)

    def loss(self, features: torch.Tensor, aux_obs: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Masked MSE on normalized targets.

        Returns the total loss (the weighted mean of the per-term losses, see
        ``term_weights``) and the loss of each term.
        """
        targets, mask = self.split(aux_obs)
        err = (self.forward(features) - self.normalize(targets)) ** 2 * mask
        parts: dict[str, torch.Tensor] = {}
        for name, s, e in self._target_cols():
            parts[name] = err[:, s:e].sum() / mask[:, s:e].sum().clamp(min=1.0)
        weights = [self.term_weights.get(name, 1.0) for name in parts]
        total = sum(w * part for w, part in zip(weights, parts.values())) / sum(weights)
        return total, parts

    def _target_cols(self) -> list[tuple[str, int, int]]:
        """Column slices of each target term in the target (not input) tensor."""
        cols, start = [], 0
        for name, s, e in self.target_terms:
            cols.append((name, start, start + e - s))
            start += e - s
        return cols


def actor_features(policy: nn.Module, obs: torch.Tensor) -> torch.Tensor:
    """Output of the last hidden layer of ``policy.actor`` (an ``nn.Sequential``
    MLP whose last module is the output ``nn.Linear``)."""
    actor = getattr(policy, "actor", None)
    if not isinstance(actor, nn.Sequential) or not isinstance(actor[-1], nn.Linear):
        raise TypeError("The aux head needs policy.actor as nn.Sequential with a final nn.Linear.")
    return actor[:-1](obs)


def actor_feature_dim(policy: nn.Module) -> int:
    actor = getattr(policy, "actor", None)
    if not isinstance(actor, nn.Sequential) or not isinstance(actor[-1], nn.Linear):
        raise TypeError("The aux head needs policy.actor as nn.Sequential with a final nn.Linear.")
    return actor[-1].in_features
