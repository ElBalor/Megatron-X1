# NecroGraft — the upper-block graft, and what "merge" actually means

`src/megatronx/graft/` implements the piece that was design-only: a complex FFN
grafted onto the upper blocks of a frozen backbone, gated so the body is
untouched at the start and exactly exportable at the end.

## The block

For each grafted decoder block:

```
base   = frozen_mlp(x)                       # SwiGLU, untouched
graft  = bridge(cat[Re(fc2(a)), Im(fc2(a))])   # complex FFN
out    = base + lambda * (graft - base)
```

- `fc1`, `fc2` are complex (`complex64`) linears; `NecroComplexActivation`
  sits between them and has a hand-written Wirtinger backward, verified by
  finite differences on real, imaginary **and phase** gradients.
- `phase` is a trainable real vector, so the backward returns `grad_phase`
  rather than `None`.
- `bridge` is `2*hidden -> hidden`. It exists because a complex activation
  cannot be folded into real weights; taking `|a|` instead would throw away the
  sign, which is the phase memory.

`lambda` starts at **0**. At that point the block is the frozen model
bit-for-bit, and `assert_parity` enforces exactly `0.0` (not "close"), so you
can prove it before spending a GPU-hour.

## Budget at Qwen3-VL-4B shape (hidden 2560, intermediate 9728)

| | per layer | upper 6 |
|---|---|---|
| complex params | 49.8 M | 299 M |
| weights (fp32) | 451 MB | 2.71 GB |
| weights + grads + AdamW states | — | **10.8 GB** |

Upper 3 layers is 5.4 GB. That is the number that decides the Colab tier; the
4-bit frozen base adds ~3 GB.

## Training recipe

1. Load the model, `graft_upper_layers(model, n_layers=6)` — everything already
   in the body has `requires_grad=False` before the graft is inserted.
2. Logit parity at `lambda = 0` on a fixed prompt; it must be exactly 0.
3. `set_lambda(blocks, 0.05)` to open the gradient path (at `lambda = 0` the
   graft receives no gradient by construction), train, ramp to 1.0.
4. Autocast must be **off** for graft parameters: HF mixed precision does not
   handle complex tensors, and that failure mode is silent NaNs.
5. Evaluate on `data/sft_eval.jsonl` (held-out site template C) before touching
   anything else.

## Export ("necromerge")

`to_real(ffn)` builds a `RealFFN` with no complex tensors and is verified to
match the complex function to `<1e-5` on random inputs:

- `fc1` input is real, so it exports as a vertical stack `[Re(W); Im(W)]`,
  shape `(2*inter, hidden)`.
- `fc2` input is complex, so it exports as the **block matrix**
  `[[A, -B], [B, A]]`, shape `(2*hidden, 2*inter)`. A vertical stack here is
  wrong and silently mixes the channels — this is the transposition bug the
  export test caught.

What this is *not*: a weight transplant into stock Qwen. The block has a
different graph (bridge, phase), so the merged artifact loads with
`trust_remote_code` and runs in `transformers`; vLLM/TGI need a plugin. Say
that in the model card rather than implying a drop-in checkpoint.

## What is verified here, and what is not

Verified locally (CPU, torch 2.8): lambda=0 bit-parity on a toy model, gradient
flow into complex weights only, phase gradient against finite differences,
complex↔real activation agreement, complex↔real FFN agreement, upper-N-only
grafting, frozen-body integrity.

Not run here: the same on a real `Qwen3-VL-4B-Instruct` checkpoint. That needs
`transformers` and a GPU, and no result is claimed until it prints a parity
number.
