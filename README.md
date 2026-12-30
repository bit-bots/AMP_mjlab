# AMP_mjlab

[中文 README](README_zh.md)

Deployment integration code is in [ccrpRepo/wbc_fsm](https://github.com/ccrpRepo/wbc_fsm), under `MJAmp State`.

G1 AMP motion control project built on top of mjlab + rsl_rl.

Key features of this repository:

- A single policy learns both locomotion (walk/run) and recovery (fall-and-get-up)
- AMP discriminator regularizes motion style and priors
- Training and deployment pipelines are consistent, with direct ONNX policy export support

## Core Idea

Instead of training separate policies for locomotion and recovery and switching between them, this project learns both capabilities in one unified policy.

Implementation highlights:

- Motion data split:
  - Walk/Run data: `src/assets/motions/g1/amp/WalkandRun`
  - Recovery data: `src/assets/motions/g1/amp/Recovery`
- Delayed termination/reset:
  - A subset of environments does not reset immediately after termination
  - These environments receive a recovery window and reset states sampled from recovery clips
- Unified AMP training:
  - One actor-critic + One AMP discriminator
  - Velocity tracking, perturbation robustness, and recovery are learned together

This reduces discontinuities caused by policy switching and yields more consistent behavior.

## Requirements

- Linux
- Python 3.11 (recommended)
- Working MuJoCo and GPU driver setup

## Quick Start

### 1. Install

```bash
conda activate mjlab
cd AMP_mjlab
python -m pip install -e .
```

### 2. Apply mjlab Patch (Optional)

If you do not apply this patch, remove `history_ordering` configuration from the code.

What this patch does:

- It adds an option for how observation history is flattened: by time (`time`) or by term (`term`).
- Default mjlab behavior supports only `term` ordering.

Patch file:

- `mjlab_patch/mjlab/managers/observation_manager.py`

Example command:

```bash
cp mjlab_patch/mjlab/managers/observation_manager.py \
  /home/crp/miniconda3/envs/mjlab/lib/python3.11/site-packages/mjlab/managers/observation_manager.py
```

### 3. List Available Tasks

```bash
python scripts/list_envs.py --keyword AMP
```

Main tasks:

- `Unitree-G1-AMP-Rough`
- `Unitree-G1-AMP-Flat`

## Training

```bash
python scripts/train.py Unitree-G1-AMP-Flat --env.scene.num-envs=4096
```

Logs are saved by default to:

- `logs/rsl_rl/g1_amp_locomotion/<time_stamp_run>/`

## Training Curve Note (Important)

- Around `2w` iterations (about 20k), the policy often suddenly learns fall-recovery behavior.
- As a result, multiple metrics in `logs` may show abrupt jumps. This is expected and not necessarily a training failure.

![Training log transition example](logs.png)

## Evaluation and Visualization

Replay with a trained checkpoint:

```bash
python scripts/play.py Unitree-G1-AMP-Rough \
  --checkpoint-file logs/rsl_rl/g1_amp_locomotion/<run_dir>/model_<iter>.pt
```

Note: ONNX export is enabled by default in both training and play workflows.

## Pi Plus Kick Task: Shot Balls and Auxiliary Head

Tasks `PiPlus-AMP-Kick` and `PiPlus-AMP-Kick-DA` (mirror augmentation).

Baseline (2026-12-30): new kick work starts from this version.

- Run `kick_gru_ball_rules_2k`, code of commit `747aa92`, seed 42, 2048 envs, 30000 iterations. It ran on one RTX 2080 Ti for about 37 h.
- Command: `PYTHONPATH=. .venv/bin/python scripts/train.py PiPlus-AMP-Kick-DA --env.scene.num-envs=2048 --agent.run-name=kick_gru_ball_rules_2k`
- Policy: `logs/rsl_rl/piplus_amp_kick_symmetric/2026-12-28_21-24-00_kick_gru_ball_rules_2k/`, files `model_29999.pt` and `policy.onnx`. Git does not track `logs/`.
- The table shows training values with exploration noise, as the mean of iterations 28737 to 29236. The older run was stopped at iteration 29236.

| Run | `ball_missed` | `kick_impact` | `kick_direction` | Episode length | Falls |
|---|---|---|---|---|---|
| Baseline, 2048 envs | -0.334 | 4.57 | 0.264 | 907 | 15.6 % |
| `kick_gru_residual_eqw_4k` (old ball rules), 4096 envs | -0.484 | 4.55 | 0.244 | 915 | 14.3 % |
| `kick_intercept100_from3000_4k` (transformer), 4096 envs | -0.335 | 3.16 | 0.111 | 893 | 16.7 % |

Limit: `ball_missed` counts misses per episode and not per shot ball. A weak touch keeps the ball in play, so there can be fewer shots per episode with the new ball rules.

Shot balls (`kick_env_cfg.py`, `BALL_SHOT_*`):

- At each ball spawn, the ball is shot at the robot with probability `shot_prob`. Else it is static.
- Curriculum: no shot balls up to iteration 3000. Then the share rises to 0.75 and the max arrival speed rises from 1 to 4 m/s at iteration 13000. The log shows `Curriculum/ball_shot_prob` and `Curriculum/ball_shot_speed`.
- A shot ball gets a kick command of at least 1.5 m/s. A contact with a shot ball is a kick only if the ball is faster than 1 m/s when the foot leaves it. Else the robot must touch the ball again. Balls that spawned static keep the old rule.
- The actor ball observation is frozen in 2 to 5 % of the steps (it keeps the previous value). There is no extra noise after a kick.
- A shot ball that passes the robot untouched is a miss. It respawns, and the reward `ball_missed` gives a penalty.
- The reward `intercept_path` (`INTERCEPT_*` constants, weight 0 now, thus off) pays the speed of the robot toward the straight path of the ball. It is active only for a shot ball that has no foot touch, rolls faster than 1 m/s and has not yet reached the robot. The paid speed is zero in a lane of 0.2 m half width around the path and rises to 1.5 m/s at 0.6 m further out. Moving away from the path gives a negative value. The goal is the line and not a point. The log shows `Episode_Reward/intercept_path`.

Actor with a GRU (`rsl_rl/modules/actor_critic_gru.py`):

- Each step, the GRU (512 units) reads the full actor observation of this step (72 values, no history). A trunk layer (512) gets the GRU output and the observation. Then the actor layers (256, 128) give the action. The critic stays dense, with 4 steps of clean state (788 values).
- The state of the GRU runs through the full episode. It starts with a learned vector.
- A training sequence has the last rollout (24 steps, context) and the present rollout (24 steps), about 1 s. The gradient goes back through both. The losses use only the present rollout, thus PPO is the same as for the dense actor.
- The mirrored samples need the state after the mirrored past. Thus the rollout also runs the GRU on the mirrored observations.
- ONNX export: inputs `obs [batch, 72]` and `state_in [batch, 512]`, outputs `actions [batch, 20]`, `state_out` and `state_init`. Give `state_init` as `state_in` at the start, then the last `state_out`.

World head (training only, `rsl_rl/modules/aux_head.py`):

- A linear layer on the trunk predicts the clean present state that the critic sees: all critic terms of one step (observation group `aux`), without the last action and the kick intensity, which the actor gets exactly. Nothing uses the prediction. For the terms that the robot senses (`KICK_WORLD_SENSED_TERMS`), the target is the correction (true value - sensor value). A loss of 1 then means no better than the sensor. The ball terms are masked if the ball is too far or new.
- The loss is the masked MSE on normalized targets, mean over the terms with equal weights (`aux_term_weights` can change them). Its share of the gradient on the GRU, against the PPO surrogate, is 0.5 up to iteration 9000 and falls to 0.05 at iteration 24000. AMPPPO sets the loss coefficient for this share (`KICK_WORLD_LOSS_SHARE`, `KICK_WORLD_FADE_ITERATIONS` in `rl_cfg.py`).
- The log shows `Loss/aux`, `Loss/aux_<term>`, `Diag/aux_loss_coef`, `Diag/aux_share_wanted` and `Diag/aux_grad_share` (measured share).
- The head is not part of the policy. The checkpoint keeps it under `aux_head_state_dict`.

Unit tests: `PYTHONPATH=. .venv/bin/python tests/test_<name>.py` for `aux_head`, `gru_actor`, `kick_mirror` and `intercept_reward`.

## Motion Data Preparation

CSV-to-NPZ conversion script:

```bash
python scripts/csv_to_npz.py --help
```

Recommended data layout:

- Raw CSV: `motion_data_csv/amp`
- Converted NPZ: `src/assets/motions/g1/amp/WalkandRun` and `src/assets/motions/g1/amp/Recovery`

If valid NPZ files exist in these folders, training config loads them automatically.

## Repository Structure

- `src/tasks/amp_loco`: AMP locomotion/recovery task implementation
- `src/tasks/amp_loco/config/g1`: G1 task registration, env configs, RL configs
- `src/tasks/amp_loco/mdp`: rewards, observations, events, termination logic
- `scripts/train.py`: training entry point
- `scripts/play.py`: playback entry point
- `scripts/csv_to_npz.py`: motion data conversion tool
- `mjlab_patch`: required local patch for mjlab

## Highlights

- One policy unifies walk/run and recovery skills
- AMP + velocity objective jointly optimize style and task performance
- Delayed reset with recovery sampling explicitly improves recovery ability
- End-to-end pipeline supports ONNX export for deployment

## Acknowledgements

- Thanks to [unitreerobotics/unitree_rl_mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab) for open-sourcing their work and inspiration.
- Thanks to [Open-X-Humanoid/TienKung-Lab](https://github.com/Open-X-Humanoid/TienKung-Lab); the rsl_rl AMP part in this project references their implementation.
