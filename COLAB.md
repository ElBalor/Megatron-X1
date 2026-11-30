# Train the graft on Colab

Nothing here downloads a "NecroGraft model". You download the stock base, then the
graft is built **in the process** by `graft_upper_layers()`. The only thing you
produce is `out/graft/graft.pt` — a few hundred MB of graft tensors, not a second
copy of a 4B body.

## 0. Verdicts before you spend GPU time

| Check | Expectation | If it fails |
|---|---|---|
| `lambda=0 logit parity` | **exactly `0.000e+00`** | stop. The surgery is wrong; tolerance will not save it. |
| `trainable` params | complex tensors present, body frozen | `graft_upper_layers` did not attach |
| loss | falls | λ is still 0, or grads are not reaching the graft |

The script prints all three and **aborts on nonzero parity** before training.

## 1. Install

Colab already ships torch; do not reinstall it. Get the code in first — upload a
zip of the folder (Runtime → Files → Upload) unless you have pushed a remote:

```bash
# on your machine, Git Bash
zip -r Megatron-X1.zip Megatron-X1 -x "*__pycache__*" "*.git*" "out/*"
```

```python
%env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
!unzip -q -o Megatron-X1.zip && %cd Megatron-X1
!pip install -q "transformers>=4.57" accelerate "huggingface-hub<1.0"
!python -c "import transformers, torch; print(transformers.__version__, torch.__version__, torch.cuda.get_device_name(0))"
```

`huggingface-hub<1.0` is not optional: hub 1.x violates `transformers`' own
`>=0.34,<1.0` pin and the import dies after a two-minute download. `%env` must run
*in its own cell* before torch is imported, or the allocator change is ignored.

## 2. Prove the loop locally first (no GPU, ~1 min)

```python
!python tools/train_graft.py --smoke --steps 120 --lr 5e-3 --lam-max 0.5
```

Expect: `parity 0.000e+00`, loss `4.34 -> ~0.8`, `save/load roundtrip ok`.
If this fails on the machine, the GPU run will fail too — fix it here for free.

## 3. Free T4 (15 GB) — the config that actually fits

```python
!python tools/train_graft.py \
  --model Qwen/Qwen3-VL-4B-Instruct \
  --layers 2 --inter 1024 --max-len 1024 --keep-head 512 \
  --steps 200 --batch-size 1 --grad-accum 8 --save-every 25 \
  --lr 1e-4 --lam-max 0.05 \
  --data data/sft_train.jsonl --eval data/sft_eval.jsonl \
  --out out/graft-t4
```

Turing has **no bf16**; the script detects that, uses fp16, and turns on a
`GradScaler` (without it fp16 gradients underflow and the run looks like a model
that refuses to learn).

The top-6 default does **not** fit a T4. The costs, all counted by preflight:
base ≈ 8.6 GB fp16, each complex FFN at full 9728 width ≈ 1.8 GB of
trainable-state, each complex-GQA graft ≈ 0.84 GB, and the attention score
matrices are `T² × 32` complex64 = **0.25 GB/layer at 1024 tokens, 2.25 GB at
3072**. Hence `--inter 1024` (0.38 GB/layer) and `--max-len 1024`:

| config | body | graft state | scores | total |
|---|---|---|---|---|
| 2 layers, inter 1024, T=1024 | 8.6 | 2.4 | 0.5 | **11.5 GB** |
| 3 layers, inter 1024, T=768 | 8.6 | 3.7 | 0.4 | **12.7 GB** (edge) |
| 4 layers, inter 1024, T=1024 | 8.6 | 4.9 | 1.0 | 14.5 GB (no) |

Preflight adds body + state + scores and refuses to start above 85% of device
memory. `--save-every 25` writes a checkpoint every 25 steps and `Ctrl-C` saves a
partial one, so a free Colab session dying at hour three costs 25 steps, not the
night. Resume with `--load out/graft-t4`.

`--keep-head 512` matters: truncating from the left deletes the system prompt
that carries the rules, which trains the model to answer without them.

## 4. A100 40 GB — the real config: top 6, FFN + complex-GQA attention

```python
!python tools/train_graft.py --layers 6 --steps 800 --batch-size 2 \
  --grad-accum 4 --lr 1e-4 --lam-max 0.05 --out out/graft-a100
# --attn is on by default; --no-attn drops the complex-GQA slot
```

≈ 8 GB base + 10.8 GB FFN graft state + 5.0 GB attention graft state ≈ 24 GB.
The attention slot needs full-sequence forwards (no KV cache), so those extra
FLOPs are expected, not a bug.

## 5. What you get

```
out/graft-t4/
  graft.pt            # trainable tensors only (graft + lambda)
  graft_config.json   # model_id, layers, lam, parity, loss, eval metrics
```

Resume by pointing `--load` at that directory; the script re-applies the same
surgery and loads the tensors, refusing unexpected keys.

## 6. Use it — anyone, any client

```python
!pip install -q -e ".[serve]"
!python tools/serve.py --model Qwen/Qwen3-VL-4B-Instruct \
    --graft out/graft-t4 --port 8000 &
```

```python
import requests
requests.post("http://localhost:8000/v1/chat/completions", json={
    "messages": [{"role": "user", "content": "You are Megatron-X1. Ship it."}],
    "stream": True}).raise_for_status()
```

`/v1/models`, `/health` and SSE streaming are OpenAI-shaped, so the Megatron-X1
agent, any OpenAI SDK, or `curl` can talk to it. On boot the server rebuilds the
surgery, checks lambda=0 parity, and **refuses to start if it is nonzero** — a
server that answers from a half-loaded graft with no error is the failure mode
worth blocking.

## 7. Two honest limits

- **Files are graft tensors, not a standalone HF repo.** Rebuilding needs this
  package: `from_pretrained` alone will not reconstruct the graft.
- **vLLM/TGI cannot serve the complex blocks.** The real-only export `to_real()`
  (block matrix `[[A,-B],[B,A]]`) is exact and tested (`<1e-5` agreement), but a
  `--export-real` flag and a `modeling_*.py` for `trust_remote_code` are not
  wired yet. Serving today goes through `tools/serve.py`.
