"""Joint position action that clips the policy action to the joint limits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.envs.mdp.actions.actions import JointPositionAction

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


class LimitedJointPositionAction(JointPositionAction):
  """``JointPositionAction`` with the raw action clipped so that the joint
  position target (offset + scale * action) stays inside the joint's soft
  position limits.

  The clipped value is also written back into the ActionManager's action
  buffer (``env.action_manager.action``, this term's slice). mjlab stores the
  raw policy output there BEFORE the terms process it, and the "last action"
  observation (mdp.last_action), action_rate_l2 / action_acc_l2 and the
  history (prev_action, prev_prev_action, shifted from it each step) read
  that buffer. Without the write-back they saw the unclipped output: one
  policy output of 1e3 or more went into the observation history, grew by
  feedback, and gave action-rate penalties up to 1e20 (kick task, ball-stop
  stage4 run at ~14k iterations).
  """

  def process_actions(self, actions: torch.Tensor):
    limits = self._entity.data.soft_joint_pos_limits[:, self._target_ids]  # (N, J, 2)
    lo = (limits[..., 0] - self._offset) / self._scale
    hi = (limits[..., 1] - self._offset) / self._scale
    actions = torch.nan_to_num(actions, nan=0.0, posinf=0.0, neginf=0.0)
    actions = torch.minimum(torch.maximum(actions, lo), hi)
    super().process_actions(actions)
    # Write the clipped action back into the ActionManager buffer. It is
    # filled with the raw output before this call (ActionManager
    # .process_action), so the overwrite here is what rewards, observations
    # and the next step's prev_action see.
    manager = getattr(self._env, "action_manager", None)
    if manager is not None:
      start = self._slice_start(manager)
      manager._action[:, start : start + self.action_dim] = actions

  def _slice_start(self, manager) -> int:
    start = getattr(self, "_manager_slice_start", None)
    if start is None:
      start = 0
      for term in manager._terms.values():
        if term is self:
          break
        start += term.action_dim
      else:
        raise RuntimeError("LimitedJointPositionAction not found in the ActionManager")
      self._manager_slice_start = start
    return start


@dataclass(kw_only=True)
class LimitedJointPositionActionCfg(JointPositionActionCfg):
  """Config for ``LimitedJointPositionAction``."""

  def build(self, env: ManagerBasedRlEnv) -> LimitedJointPositionAction:
    return LimitedJointPositionAction(self, env)
