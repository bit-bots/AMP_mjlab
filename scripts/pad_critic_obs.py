"""Make a checkpoint loadable after new critic observation terms were added
at the END of the critic group.

The critic group is concatenated with history_ordering="time": the input is
[frame t-3 | frame t-2 | frame t-1 | frame t], each frame all terms in order.
A term added last therefore adds columns at the end of EVERY frame. This
script inserts those columns into

- the critic's first layer (zero weights, so the critic computes exactly
  what it did before until it learns to use the new inputs),
- the critic observation normalizer (mean 0, var 1, std 1),
- the optimizer state of the first critic layer (zero moments),

and writes a new checkpoint. Actor, discriminator and everything else are
copied unchanged.

  .venv/bin/python scripts/pad_critic_obs.py IN.pt OUT.pt --add 1 [--history 4]
"""

import argparse
import os

import torch


def _pad_cols(t: torch.Tensor, history: int, add: int, fill: float) -> torch.Tensor:
  """Insert ``add`` columns filled with ``fill`` at the end of each of the
  ``history`` frames of the last dimension."""
  d = t.shape[-1]
  assert d % history == 0, f"input dim {d} is not a multiple of history {history}"
  frame = d // history
  parts = []
  for k in range(history):
    parts.append(t[..., k * frame : (k + 1) * frame])
    parts.append(torch.full((*t.shape[:-1], add), fill, dtype=t.dtype, device=t.device))
  return torch.cat(parts, dim=-1)


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("src")
  p.add_argument("dst")
  p.add_argument("--add", type=int, required=True, help="new critic dims per frame")
  p.add_argument("--history", type=int, default=4)
  p.add_argument("--layer", default="critic.0.weight")
  args = p.parse_args()

  ck = torch.load(args.src, map_location="cpu", weights_only=False)
  sd = ck["model_state_dict"]
  w_old = sd[args.layer]
  sd[args.layer] = _pad_cols(w_old, args.history, args.add, 0.0)
  print(f"{args.layer}: {tuple(w_old.shape)} -> {tuple(sd[args.layer].shape)}")

  norm = ck.get("privileged_obs_norm_state_dict")
  if norm is not None:
    for key, fill in (("_mean", 0.0), ("_var", 1.0), ("_std", 1.0)):
      if key in norm:
        old = norm[key]
        norm[key] = _pad_cols(old, args.history, args.add, fill)
        print(f"critic normalizer {key}: {tuple(old.shape)} -> {tuple(norm[key].shape)}")

  opt = ck.get("optimizer_state_dict")
  if opt is not None:
    n = 0
    for state in opt["state"].values():
      for key in ("exp_avg", "exp_avg_sq"):
        v = state.get(key)
        if isinstance(v, torch.Tensor) and v.shape == w_old.shape:
          state[key] = _pad_cols(v, args.history, args.add, 0.0)
          n += 1
    print(f"optimizer moments padded: {n}")
    if n not in (0, 2):
      raise RuntimeError(f"expected 2 optimizer moments of shape {tuple(w_old.shape)}, found {n}")

  os.makedirs(os.path.dirname(os.path.abspath(args.dst)), exist_ok=True)
  torch.save(ck, args.dst)
  print(f"wrote {args.dst} (iter {ck.get('iter')})")


if __name__ == "__main__":
  main()
