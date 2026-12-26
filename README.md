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

Shot balls (`kick_env_cfg.py`, `BALL_SHOT_*`):

- At each ball spawn, the ball is shot at the robot with probability `shot_prob`. Else it is static.
- Curriculum: no shot balls up to iteration 3000. Then the share rises to 0.75 and the max arrival speed rises from 1 to 4 m/s at iteration 13000. The log shows `Curriculum/ball_shot_prob` and `Curriculum/ball_shot_speed`.
- A shot ball that passes the robot untouched is a miss. It respawns, and the reward `ball_missed` gives a penalty.
- The reward `intercept_path` (`INTERCEPT_*` constants) pays the speed of the robot toward the straight path of the ball. It is active only for a shot ball that has no foot touch, rolls faster than 1 m/s and has not yet reached the robot. The paid speed is zero in a lane of 0.2 m half width around the path and rises to 1.5 m/s at 0.6 m further out. Moving away from the path gives a negative value. The goal is the line and not a point. The log shows `Episode_Reward/intercept_path`.

Auxiliary state head (training only, `rsl_rl/modules/aux_head.py`):

- A linear head on the last hidden layer of the actor predicts the true present ball position, the ball velocity (torso frame) and the base linear velocity. The targets come from the observation group `aux`. The policy does not see this group.
- The loss is the masked MSE on normalized targets, times `algorithm.aux_loss_coef` (0.1 for the kick tasks, 0 switches the head off). The log shows `Loss/aux` and `Loss/aux_<term>`.
- The head is not part of the policy. The checkpoint keeps it under `aux_head_state_dict`. The ONNX export and its input/output are the same as without the head. Checkpoints without the head load, and the head starts fresh.

Actor observation and ball history encoder (`rsl_rl/modules/temporal_encoder.py`):

- Each actor term has its own history (`kick_env_cfg.py`): the ball position `ball_pos_b` has 50 steps (`BALL_HISTORY_STEPS`, 1 s). All other actor terms have 4 steps (`ACTOR_PROPRIO_HISTORY_STEPS`). The actor group has no group history, so the layout is term-major: the steps of one term are together, oldest step first. The actor observation has 426 values. The critic keeps 4 time-major steps of all terms (788 values).
- The first module of the actor (`BallHistoryEncoder`) cuts the ball block (50 x 3) out of the actor observation. A transformer encodes it: patches of 5 steps (10 tokens), a shared linear embedding, a learned position embedding and two pre-LayerNorm blocks (d_model 64, 4 heads, FFN 128). The MLP (512, 256, 128) gets the other actor values unchanged, the ball token and the raw newest ball step.
- The rl cfg selects it with `actor.history_encoder` (`ActorHistoryEncoderCfg` in `src/tasks/amp_loco/config/piplus/rl_cfg.py`). The type `mlp` gives the dense actor on all 426 values. The critic stays a dense MLP.
- The mirror loss (`kick_symmetry.py`) uses the per-term layout `KICK_ACTOR_LAYOUT` for the actor.
- ONNX export: input `obs [batch, 426]`, output `actions [batch, 20]`.

Unit tests: `PYTHONPATH=. .venv/bin/python tests/test_aux_head.py` and `tests/test_temporal_encoder.py` and `tests/test_kick_mirror.py` (the ONNX test needs onnxruntime, else it is skipped).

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
