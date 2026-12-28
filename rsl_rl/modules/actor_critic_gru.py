"""Actor with a GRU over the full actor observation, and a dense critic.

Each step, the GRU gets the present actor observation (no history). Its state
runs through the full episode, thus there is no fixed context window. At the
start of an episode the state is a learned vector.

Layers of the actor::

    obs -> GRU -> [GRU output, obs] -> trunk -> actor MLP -> action mean
                                         |
                                         +-> [trunk, obs] -> world head (rsl_rl/modules/aux_head.py)

Training: each sequence has the steps of the last rollout (context) and of the
present rollout. The losses use only the present rollout. The gradient goes back
through the context, or to the start of the episode. Thus the GRU learns over two
times num_steps_per_env steps, and PPO keeps its usual rollout. The state before
the context is stored, without gradient.

Mirror symmetry: the mirrored samples of PPO need the state that the GRU has
after the mirrored past. Thus the rollout also runs the GRU on the mirrored
observations (``mirror_obs_fn``). Only its state is used.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from rsl_rl.modules.actor_critic import ActorCritic
from rsl_rl.utils import resolve_nn_activation, split_and_pad_trajectories, unpad_trajectories


@dataclass
class SequenceBatch:
    """What the GRU needs to process a flat mini-batch as sequences."""

    num_steps: int  # T, steps of the present rollout
    dones: torch.Tensor  # (K + T, n): the episode ended after this step
    start_state: torch.Tensor  # (A, n, H): state before the first step, A = 2 with the mirrored past
    start_fresh: torch.Tensor  # (n,): the first step is the first step of an episode
    context_obs: torch.Tensor | None = None  # (K, n, D): steps of the last rollout


class ActorCriticGRU(ActorCritic):
    # Not "recurrent" in the sense of rsl_rl (Memory, padded batches): the
    # storage gives flat mini-batches and a SequenceBatch.
    is_recurrent = False
    is_sequence = True

    def __init__(
        self,
        num_actor_obs,
        num_critic_obs,
        num_actions,
        rnn_hidden_dim: int = 512,
        trunk_dim: int = 512,
        activation="elu",
        **kwargs,
    ):
        super().__init__(trunk_dim, num_critic_obs, num_actions, activation=activation, **kwargs)
        self.num_actor_obs = num_actor_obs
        self.feature_dim = trunk_dim + num_actor_obs  # input of the world head
        self.rnn = nn.GRU(num_actor_obs, rnn_hidden_dim)
        self.initial_state = nn.Parameter(torch.zeros(rnn_hidden_dim))
        self.trunk = nn.Sequential(
            nn.Linear(rnn_hidden_dim + num_actor_obs, trunk_dim), resolve_nn_activation(activation)
        )
        # Function (N, D) -> (N, D). The algorithm sets it if it uses symmetry.
        self.mirror_obs_fn = None
        # Input of the world head in the last pass: trunk output and observation. With
        # the sensor values at the head, the trunk can hold the clean estimate itself.
        self.last_features: torch.Tensor | None = None
        self._state: torch.Tensor | None = None  # (A, N, H)
        self._fresh: torch.Tensor | None = None  # (N,)
        self._play_state: torch.Tensor | None = None  # (N, H)
        n_actor = sum(p.numel() for m in (self.rnn, self.trunk, self.actor) for p in m.parameters())
        print(f"Actor GRU: {self.rnn}, trunk: {self.trunk}, actor parameters: {n_actor}")

    # -- State ---------------------------------------------------------------
    def start_state(self) -> torch.Tensor:
        """Learned state at the start of an episode (H,), in the range of a GRU state."""
        return torch.tanh(self.initial_state)

    def _num_copies(self) -> int:
        return 1 if self.mirror_obs_fn is None else 2

    def sequence_start(self, num_envs: int) -> tuple[torch.Tensor, torch.Tensor]:
        """State before the next rollout step (A, N, H), and the fresh flags (N,)."""
        if self._state is None:
            h = self.start_state().detach()
            self._state = h.expand(self._num_copies(), num_envs, -1).clone()
            self._fresh = torch.ones(num_envs, dtype=torch.bool, device=h.device)
        return self._state, self._fresh

    def reset(self, dones=None):
        h = self.start_state().detach()
        if dones is None:
            self._state = self._fresh = self._play_state = None
            return
        done = dones.reshape(-1) > 0
        if self._state is not None:
            self._state = torch.where(done[None, :, None], h, self._state)
            self._fresh = done.clone()
        if self._play_state is not None:
            self._play_state = torch.where(done[:, None], h, self._play_state)

    # -- Forward -------------------------------------------------------------
    def _features(self, rnn_out: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        trunk = self.trunk(torch.cat([rnn_out, obs], dim=-1))
        self.last_features = torch.cat([trunk, obs], dim=-1)
        return trunk

    def _run_sequence(self, obs: torch.Tensor, seq: SequenceBatch) -> torch.Tensor:
        """GRU output for flat samples (A * T * n, D), copies first, then time."""
        steps, n = seq.num_steps, seq.dones.shape[1]
        copies = obs.shape[0] // (steps * n)
        if copies > seq.start_state.shape[0]:
            raise ValueError("The rollout has no GRU state for the mirrored samples (mirror_obs_fn is not set).")
        x = obs.view(copies, steps, n, -1).transpose(0, 1).reshape(steps, copies * n, -1)
        num_context = 0
        if seq.context_obs is not None:
            num_context = seq.context_obs.shape[0]
            context = seq.context_obs
            if copies > 1:
                mirrored = self.mirror_obs_fn(context.flatten(0, 1)).view_as(context)
                context = torch.cat([context, mirrored], dim=1)
            x = torch.cat([context, x], dim=0)
        dones = seq.dones.repeat(1, copies)
        # One padded sequence for each part of an episode in the rollout.
        padded, masks = split_and_pad_trajectories(x, dones)
        starts = torch.zeros_like(dones, dtype=torch.bool)
        starts[0] = True
        starts[1:] = dones[:-1] > 0
        env, step = starts.transpose(0, 1).nonzero(as_tuple=True)  # same order as the split
        carried = (step == 0) & ~seq.start_fresh.repeat(copies)[env]
        state = seq.start_state[:copies].reshape(copies * n, -1)[env]
        # The gradient reaches the learned vector in each episode start.
        state = torch.where(carried[:, None], state, self.start_state())
        out, _ = self.rnn(padded, state.unsqueeze(0).contiguous())
        out = unpad_trajectories(out, masks)[num_context:]
        return out.reshape(steps, copies, n, -1).transpose(0, 1).reshape(obs.shape[0], -1)

    def act(self, observations, masks=None, hidden_states: SequenceBatch | None = None):
        if hidden_states is not None:
            rnn_out = self._run_sequence(observations, hidden_states)
        else:
            n = observations.shape[0]
            state, _ = self.sequence_start(n)
            x = observations
            if self.mirror_obs_fn is not None:
                x = torch.cat([x, self.mirror_obs_fn(x)], dim=0)
            out, new_state = self.rnn(x.unsqueeze(0), state.reshape(1, x.shape[0], -1).contiguous())
            self._state = new_state.view(state.shape)
            rnn_out = out[0, :n]
        self.update_distribution(self._features(rnn_out, observations))
        return self.distribution.sample()

    def inference_step(self, observations, state):
        """Pure function for the export: (obs, state (N, H)) -> (actions, new state)."""
        out, new_state = self.rnn(observations.unsqueeze(0), state.unsqueeze(0))
        return self.actor(self._features(out[0], observations)), new_state[0]

    def act_inference(self, observations):
        """One step with an internal state. Call ``reset(dones)`` after a reset."""
        n = observations.shape[0]
        if self._play_state is None or self._play_state.shape[0] != n:
            self._play_state = self.start_state().detach().expand(n, -1).clone()
        actions, self._play_state = self.inference_step(observations, self._play_state)
        return actions
