"""Reward-weight curricula: fade some terms out, ramp others in over training.

``env.common_step_counter`` is a raw env-step count (incremented once per
``env.step()`` call), not a PPO iteration count. With ``num_steps_per_env=24``
(rl_cfg.py), iteration N corresponds to ``common_step_counter == N * 24`` --
callers pass iteration-scaled step thresholds, matching the existing
``commands_vel`` curriculum's convention (src/tasks/velocity/mdp/curriculums.py).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def _base_weight(term_cfg) -> float:
  """The term's original configured weight, cached on first curriculum call so
  repeated invocations (every reset) scale from the same reference instead of
  compounding."""
  if not hasattr(term_cfg, "_curriculum_base_weight"):
    term_cfg._curriculum_base_weight = term_cfg.weight
  return term_cfg._curriculum_base_weight


def stage_reward_weight_scale(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  reward_names: list[str],
  stages: list[tuple[int, float]],
) -> torch.Tensor:
  """Hard step-changes with several stages. ``stages`` is a list of
  (step, scale). Once ``env.common_step_counter`` passes a step, the reward
  weights are the original weight times that stage's scale (the last passed
  stage wins). Before the first step the original weight holds."""
  del env_ids
  scale = 1.0
  for step, stage_scale in stages:
    if env.common_step_counter >= step:
      scale = stage_scale
  for name in reward_names:
    term_cfg = env.reward_manager.get_term_cfg(name)
    term_cfg.weight = _base_weight(term_cfg) * scale
  return torch.tensor(scale)


def fade_reward_weights_linear(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  reward_names: list[str],
  start_step: int,
  end_step: int,
  end_scale: float = 0.1,
) -> torch.Tensor:
  """Linearly fade the given reward terms' weights from 1x their original
  value (at/before ``start_step``) down to ``end_scale``x (at/after
  ``end_step``), holding flat outside that range.

  Used to fade out the kick task's dense approach-shaping rewards
  (move_to_ball, torso_orient_to_ball, right_foot_ball_contact) once the
  policy has learned to reliably reach and touch the ball, so it stops
  leaning on them and lets kick_impact / the AMP style term drive the rest.
  """
  del env_ids
  step = env.common_step_counter
  span = max(end_step - start_step, 1)
  frac = min(max((step - start_step) / span, 0.0), 1.0)
  scale = 1.0 - (1.0 - end_scale) * frac
  for name in reward_names:
    term_cfg = env.reward_manager.get_term_cfg(name)
    term_cfg.weight = _base_weight(term_cfg) * scale
  return torch.tensor(scale)


def anneal_reward_param_linear(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  reward_name: str,
  param_name: str,
  start_step: int,
  end_step: int,
  start_value: float,
  end_value: float,
) -> torch.Tensor:
  """Linearly anneal one of a reward term's own params (not its weight) from
  ``start_value`` to ``end_value`` over ``[start_step, end_step]``, holding
  flat outside that range.

  Used to narrow ``kick_direction_reward``'s ``sigma`` (the angular tolerance
  for "close enough" direction) over training: wide/forgiving at first so the
  robot can discover the reward at all, tightening later to demand real
  directional accuracy.
  """
  del env_ids
  step = env.common_step_counter
  span = max(end_step - start_step, 1)
  frac = min(max((step - start_step) / span, 0.0), 1.0)
  value = start_value + (end_value - start_value) * frac
  term_cfg = env.reward_manager.get_term_cfg(reward_name)
  term_cfg.params[param_name] = value
  return torch.tensor(value)


def disable_termination_at_step(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  term_name: str,
  step: int,
) -> torch.Tensor:
  """Hard step-change for a TERMINATION term (not a reward): once
  ``env.common_step_counter`` passes ``step``, set the term's own
  ``enabled=False`` param so it never fires again -- requires the
  termination function to accept and honor an ``enabled`` kwarg (see
  ``object_contact``, mdp/terminations.py). Mirrors
  ``bump_reward_weight_at_step``, but TerminationManager (not RewardManager)
  re-reads ``term_cfg.params`` fresh every ``compute()`` call, so mutating
  the params dict here works the same way.
  """
  del env_ids
  term_cfg = env.termination_manager.get_term_cfg(term_name)
  if env.common_step_counter >= step:
    term_cfg.params["enabled"] = False
  return torch.tensor(float(term_cfg.params.get("enabled", True)))


def terrain_flat_fraction_curriculum(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  flat_cols: tuple[int, ...],
  nonflat_cols: tuple[int, ...],
  start_nonflat_frac: float,
  end_nonflat_frac: float,
  end_step: int,
) -> torch.Tensor:
  """On every reset, reassign each resetting env's terrain COLUMN (not row --
  see ``TerrainGeneratorCfg``/``TerrainEntity`` in mjlab.terrains): the
  probability of landing on a non-flat column ramps linearly from
  ``start_nonflat_frac`` (at step 0) to ``end_nonflat_frac`` (at
  ``end_step``), held flat thereafter. Only resetting envs are touched, so
  the actual population fraction converges to the scheduled target as
  episodes churn, not instantaneously.

  Must run BEFORE the reset-mode events that place the robot -- it does,
  since ``ManagerBasedRlEnv._reset_idx`` calls ``curriculum_manager.compute()``
  ahead of ``event_manager.apply(mode="reset", ...)``, and
  ``reset_from_motion_data`` reads ``env.scene.env_origins`` (which this
  mutates via ``terrain.env_origins``) to place the robot.

  No-op if the scene has no procedural terrain generator (e.g. a plain
  flat-plane terrain, which has no columns to choose between).
  """
  terrain = env.scene.terrain
  if terrain is None or terrain.terrain_origins is None:
    return torch.tensor(0.0)

  step = env.common_step_counter
  frac = min(max(step / max(end_step, 1), 0.0), 1.0)
  nonflat_frac = start_nonflat_frac + (end_nonflat_frac - start_nonflat_frac) * frac

  n = env_ids.shape[0]
  is_nonflat = torch.rand(n, device=env.device) < nonflat_frac
  flat_cols_t = torch.tensor(flat_cols, device=env.device)
  nonflat_cols_t = torch.tensor(nonflat_cols, device=env.device)
  flat_choice = flat_cols_t[torch.randint(0, len(flat_cols), (n,), device=env.device)]
  nonflat_choice = nonflat_cols_t[
    torch.randint(0, len(nonflat_cols), (n,), device=env.device)
  ]
  chosen_cols = torch.where(is_nonflat, nonflat_choice, flat_choice)

  terrain.terrain_types[env_ids] = chosen_cols
  # Row (difficulty level) is left as whatever each env already has -- rows
  # aren't used as a difficulty axis here, just extra random variety within
  # a chosen column.
  terrain.env_origins[env_ids] = terrain.terrain_origins[
    terrain.terrain_levels[env_ids], terrain.terrain_types[env_ids]
  ]
  return torch.tensor(nonflat_frac)


def bump_reward_weight_at_step(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  reward_names: list[str],
  step: int,
  scale: float,
) -> torch.Tensor:
  """Hard step-change: once ``env.common_step_counter`` passes ``step``,
  multiply the given reward terms' weights by ``scale`` (relative to their
  original configured value); holds their original weight before that.

  Used to tighten the kick task's foot-slip/torque penalties once the policy
  has already learned to kick, rather than fighting exploration with a strict
  penalty from the start.
  """
  del env_ids
  past = env.common_step_counter >= step
  for name in reward_names:
    term_cfg = env.reward_manager.get_term_cfg(name)
    term_cfg.weight = _base_weight(term_cfg) * (scale if past else 1.0)
  return torch.tensor(scale if past else 1.0)


def stage_event_param(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  event_name: str,
  param_name: str,
  stages: list[tuple[int, float]],
) -> torch.Tensor:
  """Set an event term's param by stages: ``stages`` is a list of
  (step, value); the last stage whose step ``env.common_step_counter`` has
  passed wins. Steps are env steps (iteration * num_steps_per_env)."""
  del env_ids
  value = stages[0][1]
  for step, stage_value in stages:
    if env.common_step_counter >= step:
      value = stage_value
  env.event_manager.get_term_cfg(event_name).params[param_name] = value
  return torch.tensor(float(value))


def ball_stop_aim_curriculum(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  event_name: str,
  stages: list[float],
  promote_rate: float = 0.6,
  eval_episodes: int = 20_000,
  ball_name: str = "ball",
  start_stage: int = 0,
  behind_tol: float = 0.05,
  stage_params: dict[int, dict[str, dict]] | None = None,
  stage_param: str = "aim_std",
  prev_stage_param: str | None = None,
  promote_on_band: bool = False,
  stage_promote: dict[int, dict] | None = None,
) -> dict[str, torch.Tensor]:
  """Ball-stopping aim spread by stages, promoted by performance.

  ``stage_promote``: {stage: {"promote_rate": r, "promote_on_band": bool}},
  overrides of the promotion rule for leaving that stage (e.g. all balls of
  the stage at a higher rate instead of the newest band only).
  Stages may repeat a value (a stage that only adds ``stage_params``); the
  newest band (``prev_stage_param``) is then that of the last stage with a
  smaller value.

  ``stage_param``: the event param the stages set, ``aim_std`` (Gaussian
  sigma) or ``aim_bound`` (bound b of the "mixture" aim distribution, see
  ``_sample_aim_offset`` in mdp/events.py). ``prev_stage_param``: if set,
  gets the value of the stage before (0 in stage 0), e.g. ``aim_bound_prev``
  for the newest band. ``promote_on_band``: count only the balls whose aim
  offset (``env.bs_aim_offset``) is in the newest band [prev, current] for
  the promotion, so the stage goes up when the new, wider balls work, not
  when the easy ones in the middle do.

  ``stage_params``: {stage: {event name: {param: value}}}, extra event
  params from that stage on (each stage applies all entries <= itself, in
  order; e.g. far / lofted balls). ``start_stage``: stage at the first call
  (resuming a run or play; the stage is not saved in checkpoints).

  An episode counts as good when it ended successfully (``env.bs_success``)
  and at that moment the ball is not behind the robot's START position
  (``ball_behind_start``: not more than ``behind_tol`` behind the line
  through the start position, perpendicular to the start heading), no
  matter where the robot is now. How far in front and how fast it still
  rolls do not matter. All other ended episodes (miss, fall, timeout) count as failures.

  Runs before the reset events, so the ball / flags still show the end of
  the finished episode. Every ``eval_episodes`` ended episodes the rate is
  checked; at ``>= promote_rate`` the next stage's sigma is written into the
  ``aim_std`` param of ``event_name``. Stages only go up.

  "Ignore" balls (``env.bs_ignore``, rolled away / across, the robot should
  stand) do not count for the promotion. Logged over the same windows:
  ``ignore_success_rate`` (ended without a fall or time-out) and
  ``ignore_robot_dist`` (mean distance, m, of the base from its start
  position at the end of an ignore episode).
  """
  if not hasattr(env, "bs_aim_stage"):
    env.bs_aim_stage = min(max(start_stage, 0), len(stages) - 1)
    env.bs_aim_eps = 0
    env.bs_aim_good = 0
    env.bs_aim_last_rate = 0.0
    env.bs_ign_eps = 0
    env.bs_ign_good = 0
    env.bs_ign_dist = 0.0
    env.bs_ign_last_rate = 0.0
    env.bs_ign_last_dist = 0.0
  params = env.event_manager.get_term_cfg(event_name).params

  def _prev_value(stage: int) -> float:
    smaller = [v for v in stages[:stage] if v < stages[stage]]
    return max(smaller) if smaller else 0.0

  def _apply(stage: int) -> None:
    params[stage_param] = stages[stage]
    if prev_stage_param is not None:
      params[prev_stage_param] = _prev_value(stage)
    for st in sorted((stage_params or {}).keys()):
      if st > stage:
        break
      for ev, kv in stage_params[st].items():
        env.event_manager.get_term_cfg(ev).params.update(kv)

  _apply(env.bs_aim_stage)

  # First reset (before any episode) or nothing to count.
  if hasattr(env, "bs_success") and not isinstance(env_ids, slice) and env.common_step_counter > 0:
    ids = env_ids
    if ids.numel() > 0:
      from .rewards import ball_behind_start

      ball = env.scene[ball_name]
      ignore = getattr(env, "bs_ignore", None)
      if ignore is not None:
        ign_ids = ids[ignore[ids]]
        if ign_ids.numel() > 0:
          robot = env.scene["robot"]
          d = torch.norm(
            robot.data.root_link_pos_w[ign_ids, :2] - env.bs_start_xy[ign_ids], dim=-1
          )
          env.bs_ign_eps += int(ign_ids.numel())
          env.bs_ign_good += int(env.bs_success[ign_ids].sum().item())
          env.bs_ign_dist += float(d.sum().item())
        ids = ids[~ignore[ids]]
      good = env.bs_success[ids] & ~ball_behind_start(env, ball, ids, tol=behind_tol)
      rule = (stage_promote or {}).get(env.bs_aim_stage, {})
      on_band = rule.get("promote_on_band", promote_on_band)
      if on_band and prev_stage_param is not None and hasattr(env, "bs_aim_offset"):
        lo = _prev_value(env.bs_aim_stage)
        in_band = env.bs_aim_offset[ids].abs() >= lo
        good = good[in_band]
        ids = ids[in_band]
      env.bs_aim_eps += int(ids.numel())
      env.bs_aim_good += int(good.sum().item())
      if env.bs_aim_eps >= eval_episodes:
        env.bs_aim_last_rate = env.bs_aim_good / env.bs_aim_eps
        rate_needed = rule.get("promote_rate", promote_rate)
        if env.bs_aim_last_rate >= rate_needed and env.bs_aim_stage < len(stages) - 1:
          env.bs_aim_stage += 1
          _apply(env.bs_aim_stage)
        env.bs_aim_eps = 0
        env.bs_aim_good = 0
        if env.bs_ign_eps > 0:
          env.bs_ign_last_rate = env.bs_ign_good / env.bs_ign_eps
          env.bs_ign_last_dist = env.bs_ign_dist / env.bs_ign_eps
        env.bs_ign_eps = 0
        env.bs_ign_good = 0
        env.bs_ign_dist = 0.0

  return {
    "stage": torch.tensor(float(env.bs_aim_stage)),
    stage_param: torch.tensor(float(stages[env.bs_aim_stage])),
    "not_behind_rate": torch.tensor(float(env.bs_aim_last_rate)),
    "ignore_success_rate": torch.tensor(float(env.bs_ign_last_rate)),
    "ignore_robot_dist": torch.tensor(float(env.bs_ign_last_dist)),
  }
