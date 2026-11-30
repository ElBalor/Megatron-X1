"""SFT the NecroGraft on a frozen Qwen base.

What this does, in order, and refuses to skip:

  1. load the stock instruct checkpoint (nothing custom is downloaded: the graft
     is surgery performed *here*, not a pretrained artifact);
  2. capture reference logits on a probe batch;
  3. graft the top N MLPs and **prove lambda=0 parity** — the grafted model must
     produce bit-identical logits, otherwise the surgery is wrong and every
     later second of GPU time is wasted;
  4. ramp lambda off zero (it must be nonzero: at lambda=0 the graft weights get
     no gradient at all, by construction), then train only graft parameters;
  5. score the held-out SFT rows with the same `parse_action` the runtime uses;
  6. save the graft, not the 4B body — 2.7 GB of graft is not worth re-uploading
     a base you can fetch.

    python tools/train_graft.py --model Qwen/Qwen3-VL-4B-Instruct --layers 2 \
        --data data/sft_train.jsonl --eval data/sft_eval.jsonl --out out/graft-t4

Honest status: the training loop is exercised locally by `--smoke` on a tiny
random model, but the Qwen path has NEVER been executed (no GPU here, and this
machine's `transformers` is broken by a huggingface-hub version clash). Treat the
first Colab run as debugging, not as a result.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
import torch.nn as nn

from megatronx.graft import (graft_attention_upper_layers, graft_state,
                            graft_summary, graft_upper_layers, load_graft,
                            logit_parity, save_graft, set_lambda)
from megatronx.policy import parse_action


def chunked_ce(logits: torch.Tensor, labels: torch.Tensor,
               chunk: int = 256) -> torch.Tensor:
    """Causal-LM cross-entropy without an fp32 copy of the whole vocabulary.

    `logits.float()` at 1024 x 151936 is ~600 MB, and the fused loss allocates
    the same again for its log-softmax; on a 15 GB T4 that transient is what
    ended the run at step 21. The mathematics is unchanged: the sum of the
    per-token losses divided by the number of scored tokens.
    """
    if labels.shape[1] != logits.shape[1]:
        raise ValueError("labels and logits must be the same length")
    logits = logits[:, :-1]
    labels = labels[:, 1:]
    total = torch.zeros((), dtype=torch.float32, device=logits.device)
    count = 0
    for start in range(0, logits.shape[1], chunk):
        piece = logits[:, start:start + chunk].float()
        target = labels[:, start:start + chunk].reshape(-1)
        keep = target.ne(-100)
        if not bool(keep.any()):
            continue
        total = total + torch.nn.functional.cross_entropy(
            piece.reshape(-1, piece.shape[-1])[keep], target[keep],
            reduction="sum")
        count += int(keep.sum())
    if not count:
        raise RuntimeError("batch has no scored tokens: every label is -100")
    return total / count


# --------------------------------------------------------------------- loading
def pick_dtype(device: str) -> torch.dtype:
    if not str(device).startswith("cuda"):
        return torch.float32
    # Turing (T4, sm75) has no bf16 hardware. `is_bf16_supported()` returns True
    # there anyway because recent torch counts *emulated* bf16, which runs
    # through fp32 and is several times slower — check the capability directly.
    major = torch.cuda.get_device_capability()[0]
    return torch.bfloat16 if major >= 8 else torch.float16


def load_model(model_id: str, device: str, dtype: torch.dtype):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    import transformers

    last_error: Exception | None = None
    for name in ("AutoModelForImageTextToText", "AutoModelForCausalLM"):
        cls = getattr(transformers, name, None)
        if cls is None:
            continue
        for kwargs in ({"dtype": dtype}, {"torch_dtype": dtype}):
            try:
                model = cls.from_pretrained(model_id, **kwargs)
                return tok, model.to(device)
            except TypeError as exc:      # old transformers: torch_dtype
                last_error = exc
            except ValueError as exc:
                last_error = exc
    raise RuntimeError(f"could not load {model_id}: {last_error}")


def load_rows(path: str | Path, limit: int = 0) -> list[dict]:
    rows: list[dict] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def encode(tok, messages: list[dict]) -> tuple[list[int], list[int]]:
    """Chat-template ids with the prompt masked out of the loss.

    The template is applied twice: both times by the tokenizer, never by hand.
    """
    full = tok.apply_chat_template(messages, tokenize=False,
                                   add_generation_prompt=False)
    prompt = tok.apply_chat_template(messages[:-1], tokenize=False,
                                     add_generation_prompt=True)
    full_ids = tok(full, add_special_tokens=False)["input_ids"]
    prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    n = min(len(prompt_ids), len(full_ids))
    if full_ids[:n] != prompt_ids[:n]:                 # template drift guard
        n = 0
        while n < min(len(full_ids), len(prompt_ids)) and \
                full_ids[n] == prompt_ids[n]:
            n += 1
    return full_ids, [-100] * n + full_ids[n:]


def truncate(ids: list[int], labels: list[int], max_len: int,
             keep_head: int = 0) -> tuple[list[int], list[int]]:
    """Drop the middle, never the rules or the answer.

    The system prompt carries the contract and sits at the *front*; the assistant
    action sits at the *back*. Truncating from the left (the obvious approach)
    silently deletes the rules and trains the model to answer without them, so
    keep `keep_head` tokens of the prompt and the tail that holds the target.
    """
    if len(ids) <= max_len:
        return ids, labels
    head = min(keep_head, max_len)
    tail = max_len - head
    return ids[:head] + ids[-tail:], labels[:head] + labels[-tail:]


def collate(tok, rows: list[dict], max_len: int,
            keep_head: int = 0) -> dict[str, torch.Tensor]:
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    seqs = []
    for row in rows:
        ids, labels = encode(tok, row["messages"])
        ids, labels = truncate(ids, labels, max_len, keep_head)
        seqs.append((ids, labels))
    width = max(len(i) for i, _ in seqs)
    input_ids, labels_t, masks = [], [], []
    for ids, labels in seqs:
        gap = width - len(ids)
        input_ids.append(ids + [pad] * gap)
        labels_t.append(labels + [-100] * gap)
        masks.append([1] * len(ids) + [0] * gap)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(masks, dtype=torch.long),
        "labels": torch.tensor(labels_t, dtype=torch.long),
    }


# -------------------------------------------------------------------- training
def logits_of(out):
    logits = getattr(out, "logits", None)
    if logits is None and isinstance(out, dict):
        logits = out.get("logits")
    if logits is None:
        raise RuntimeError("model returned no logits")
    return logits


def trainable_params(model: nn.Module):
    return [p for p in model.parameters() if p.requires_grad]


def graft_bytes(groups) -> int:
    """Weights + grads + AdamW m,v = 4x the weight bytes."""
    weights = 0
    for group in groups:
        for block in group:
            for p in block.parameters():
                if p.requires_grad:
                    weights += p.numel() * (8 if p.is_complex() else 4)
    return 4 * weights


class _FiniteCheck:
    """torch.isfinite in a form that is guaranteed to accept complex grads."""

    @staticmethod
    def holds(grad) -> bool:
        if grad.is_complex():
            return bool(torch.isfinite(grad.real).all()
                        and torch.isfinite(grad.imag).all())
        return bool(torch.isfinite(grad).all())


class ComplexSafeScaler:
    """Dynamic fp16 loss scaling that complex weights survive.

    torch.amp.GradScaler fuses the unscale into
    `_amp_foreach_non_finite_check_and_unscale_cuda`, which has no ComplexFloat
    kernel and raises NotImplementedError. The graft's weights are complex64, so
    the fused path is unusable; this performs the same arithmetic with plain
    tensor ops, which do support complex. Same interface the loop already uses.
    """

    def __init__(self, init_scale: float = 2.0 ** 12, max_scale: float = 2.0 ** 16,
                 min_scale: float = 1.0):
        self._scale = float(init_scale)
        self._max, self._min = float(max_scale), float(min_scale)
        self._found_inf = False
        self.steps_skipped = 0

    def is_enabled(self) -> bool:
        return True

    @property
    def scale_value(self) -> float:
        return self._scale

    def scale(self, loss):
        return loss * self._scale

    def unscale_(self, opt) -> None:
        self._found_inf = False
        for group in opt.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                if not _FiniteCheck.holds(p.grad):
                    self._found_inf = True
                p.grad.div_(self._scale)

    def step(self, opt) -> None:
        if self._found_inf:
            opt.zero_grad(set_to_none=True)
            return
        opt.step()

    def update(self) -> None:
        if self._found_inf:
            self.steps_skipped += 1
            self._scale = max(self._scale * 0.5, self._min)
        else:
            self._scale = min(self._scale * 2.0, self._max)


def make_scaler(device: str, dtype) -> dict | None:
    if not str(device).startswith("cuda") or dtype != torch.float16:
        return None
    return {"scaler": ComplexSafeScaler()}


def attention_peak_bytes(attn_blocks, max_len: int) -> int:
    """The T^2 score matrix, complex64, per layer — the thing that kills a T4."""
    total = 0
    for block in attn_blocks:
        heads = block.graft.n_heads
        total += heads * max_len * max_len * 8
    return total


def preflight(groups, device: str, force: bool, attn_blocks=(),
              max_len: int = 0, base_gb: float = 0.0) -> bool:
    need = graft_bytes(groups) / 2 ** 30
    print(f"estimated graft training state: {need:.1f} GB")
    if base_gb:
        print(f"frozen body: {base_gb:.1f} GB")
    peak = attention_peak_bytes(attn_blocks, max_len) / 2 ** 30 if max_len else 0.0
    if peak:
        print(f"attention score matrices at {max_len} tokens: {peak:.2f} GB peak")
    if not str(device).startswith("cuda"):
        return True
    total = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
    usable = 0.85 * total
    print(f"device {total:.1f} GB, budget {usable:.1f} GB (plus the base body)")
    total_need = base_gb + need + peak
    if total_need > usable and not force:
        print(f"ABORT: body + graft state + score matrices = {total_need:.1f} GB "
              f"will not fit in {usable:.1f} GB. Lower --layers or --inter, "
              f"shorten --max-len, or pass --force if you know the estimate is "
              f"wrong.", file=sys.stderr)
        return False
    return True


def batch_stream(rows: list[dict], tok, args, device: str):
    """Endless shuffled batches; deterministic given --seed."""
    order: list[int] = []
    rng = torch.Generator().manual_seed(args.seed)
    while True:
        if not order:
            order = torch.randperm(len(rows), generator=rng).tolist()
        take, order = order[:args.batch_size], order[args.batch_size:]
        batch = collate(tok, [rows[i] for i in take], args.max_len,
                        args.keep_head)
        yield {k: v.to(device) for k, v in batch.items()}


def describe_arch(model, blocks, attn_blocks) -> None:
    """One-shot printout of what was actually grafted, so a log is self-describing."""
    try:
        total = len(model.model.layers)
    except AttributeError:
        total = max(len(blocks), len(attn_blocks))
    print("architecture:", flush=True)
    for i, b in enumerate(blocks):
        g = b.graft
        n = sum(p.numel() for p in g.parameters())
        print(f"  ffn  layer {total - len(blocks) + i:2d}  hidden {g.hidden}  "
              f"inter {g.inter}  complex {2 * g.fc1.weight.numel() / 1e6:.1f}M  "
              f"params {n / 1e6:.1f}M  lambda0 {float(b.lam.detach()):.3f}",
              flush=True)
    for i, a in enumerate(attn_blocks):
        g = a.graft
        n = sum(p.numel() for p in g.parameters())
        print(f"  attn layer {total - len(attn_blocks) + i:2d}  hidden {g.hidden}  "
              f"heads {g.n_heads}/{g.n_kv_heads}  head_dim {g.head_dim}  "
              f"rope_theta {g.rope_base:g}  born weights (no softmax)  "
              f"params {n / 1e6:.1f}M  lambda0 {float(a.lam.detach()):.3f}",
              flush=True)


def train(model, groups, batches, args, device: str,
          scaler: dict | None = None, on_step=None, n_rows: int = 0) -> list[float]:
    """`groups` is the list of gated block groups (FFN, attention) to open.

    `scaler` is a {'scaler': GradScaler} box, used on fp16 devices (a T4 has no
    bf16). Without it, fp16 gradients underflow to zero and the run looks like a
    model that refuses to learn.
    """
    params = trainable_params(model)
    if not params:
        raise RuntimeError("no trainable parameters: the graft did not attach")
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    scaler = (scaler or {}).get("scaler")
    scaled = scaler is not None and scaler.is_enabled()
    losses: list[float] = []
    started = time.time()
    model.train()
    for step in range(args.steps):
        # lambda must leave 0.0: at exactly 0 the graft's weights get no
        # gradient, so "train from zero" is a no-op that looks like training.
        lam = args.lam_max * min(1.0, (step + 1) / max(1, args.lam_warmup))
        for group in groups:
            set_lambda(group, lam)
        batch = next(batches)
        # Score the loss here rather than inside the model, in vocabulary
        # chunks: passing labels in makes the model build an fp32 copy of every
        # logit at once, which is ~2 GB of transient on a 15 GB card.
        labels = None
        if getattr(args, "ce_chunk", 0) and "labels" in batch:
            batch = dict(batch)          # never mutate the caller's batch
            labels = batch.pop("labels")
        out = model(**batch)
        logits = getattr(out, "logits", None)
        if logits is None and isinstance(out, dict):
            logits = out.get("logits")
        if labels is not None and logits is None:
            # A model that returns no logits has to score its own loss.
            out = model(**batch, labels=labels)
            logits = getattr(out, "logits", None)
            if logits is None and isinstance(out, dict):
                logits = out.get("logits")
        if labels is not None and logits is not None:
            loss = chunked_ce(logits, labels, args.ce_chunk)
        else:
            loss = out.get("loss") if isinstance(out, dict) else getattr(out, "loss", None)
        if loss is None:
            raise RuntimeError("model returned no loss; labels were dropped")
        if loss is None or not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}: {loss}")
        if scaled:
            scaler.scale(loss / args.grad_accum).backward()
        else:
            (loss / args.grad_accum).backward()
        if (step + 1) % args.grad_accum == 0:
            if scaled:
                scaler.unscale_(opt)          # clipping needs real magnitudes
            torch.nn.utils.clip_grad_norm_(params, args.clip)
            if scaled:
                scaler.step(opt)
                scaler.update()
            else:
                opt.step()
            opt.zero_grad(set_to_none=True)
        losses.append(float(loss.detach()))
        if step % args.log_every == 0:
            rate = (step + 1) / max(1e-6, time.time() - started)
            seen = (step + 1) * args.batch_size * args.grad_accum
            epoch = seen / n_rows if n_rows else 0.0
            ema = sum(losses[-20:]) / len(losses[-20:])
            lr = opt.param_groups[0]["lr"]
            print(f"step {step:5d}  epoch {epoch:5.2f}  loss {losses[-1]:.4f}  "
                  f"ema {ema:.4f}  lam {lam:.4f}  lr {lr:.1e}  "
                  f"{rate:5.2f} it/s", flush=True)
        if on_step is not None:
            on_step(step, losses)          # periodic save; a disconnect is cheap
    return losses


# ----------------------------------------------------------------- evaluation
@torch.no_grad()
def evaluate(model, tok, rows: list[dict], args, device: str) -> dict:
    model.eval()
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    target_ok = parsed = 0
    for row in rows[:args.eval_limit]:
        messages = row["messages"]
        try:
            target = json.loads(messages[-1]["content"])
        except json.JSONDecodeError:
            continue
        prompt = tok.apply_chat_template(messages[:-1], tokenize=False,
                                         add_generation_prompt=True)
        prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        prompt_ids, _ = truncate(prompt_ids, prompt_ids, args.max_len,
                                 args.keep_head)
        ids = tok.pad({"input_ids": prompt_ids}, return_tensors="pt",
                      return_attention_mask=True).to(device)
        out = model.generate(**ids, max_new_tokens=args.max_new_tokens,
                             do_sample=False, pad_token_id=pad)
        text = tok.decode(out[0][ids["input_ids"].shape[1]:],
                          skip_special_tokens=True)
        action = parse_action(text)
        if action is None:
            continue
        parsed += 1
        if action["action"] == str(target.get("action", "")).lower():
            target_ok += 1
    n = max(1, len(rows[:args.eval_limit]))
    return {"rows": len(rows[:args.eval_limit]), "parsed": parsed,
            "action_match": target_ok, "parse_rate": parsed / n,
            "action_accuracy": target_ok / n}


# ----------------------------------------------------------------------- smoke
class _TinyAttention(nn.Module):
    """Enough of an attention module for the geometry probe."""

    def __init__(self, hidden: int = 32, heads: int = 4):
        super().__init__()
        self.num_heads = heads
        self.num_key_value_heads = heads // 2
        self.head_dim = hidden // heads
        self.q_proj = nn.Linear(hidden, hidden)

    def forward(self, hidden_states, attention_mask=None, position_ids=None,
                past_key_value=None, use_cache=False, **kwargs):
        return hidden_states + 0.1 * torch.tanh(self.q_proj(hidden_states))


class _TinyLayer(nn.Module):
    def __init__(self, hidden: int, inter: int):
        super().__init__()
        self.self_attn = _TinyAttention(hidden)
        self.mlp = nn.Sequential(nn.Linear(hidden, inter), nn.GELU(),
                                 nn.Linear(inter, hidden))

    def forward(self, x):
        return x + self.self_attn(x) + self.mlp(x)


class _TinyModel(nn.Module):
    """Just enough surface for the loop: .layers[].mlp, and a loss head."""

    def __init__(self, vocab: int = 128, hidden: int = 32, inter: int = 64,
                 layers: int = 3):
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList([_TinyLayer(hidden, inter)
                                     for _ in range(layers)])
        self.head = nn.Linear(hidden, vocab)

    def forward(self, input_ids=None, attention_mask=None, labels=None):
        h = self.embed(input_ids)
        for layer in self.layers:
            h = layer(h)
        logits = self.head(h)
        loss = None
        if labels is not None:
            loss = nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)), labels.view(-1),
                ignore_index=-100)
        return {"loss": loss, "logits": logits}


def smoke(args) -> int:
    """Prove the loop itself without transformers, a tokenizer, or a GPU."""
    if (args.steps, args.lr, args.lam_max) == (300, 1e-4, 0.05):
        # The real-run defaults are far too gentle to move a random toy model
        # in a minute; only override when the caller left them untouched.
        args.steps, args.lr, args.lam_max = 120, 5e-3, 0.5
    torch.manual_seed(0)
    model = _TinyModel(vocab=64, hidden=32, inter=64, layers=3)
    probe = torch.randint(0, 64, (2, 12))
    labels = probe.clone()
    with torch.no_grad():
        ref = logits_of(model(input_ids=probe)).float().clone()
    blocks = graft_upper_layers(model, n_layers=2)
    attn_blocks = (graft_attention_upper_layers(model, n_layers=2, hidden=32)
                   if args.attn else [])
    with torch.no_grad():
        now = logits_of(model(input_ids=probe)).float()
    diff = logit_parity(ref, now)
    print(f"parity at lambda=0: {diff:.3e} "
          f"(attention graft {'on' if attn_blocks else 'off'})")
    if diff != 0.0:
        print("FAIL: graft changed the model at lambda=0", file=sys.stderr)
        return 1

    # Overfit ONE batch. Random targets every step prove nothing: with the body
    # frozen, the only way to show the gradient is real is that a fixed target
    # becomes reachable through the graft alone.
    fixed = {"input_ids": torch.randint(0, 64, (2, 12)),
             "labels": torch.randint(0, 64, (2, 12))}
    batches = (fixed for _ in range(args.steps))
    losses = train(model, [g for g in (blocks, attn_blocks) if g], batches,
                   args, "cpu")
    first, last = sum(losses[:5]) / 5, sum(losses[-5:]) / 5
    print(f"smoke: {len(losses)} steps, mean loss {first:.4f} -> {last:.4f}")
    print("trainable:", graft_summary(model))
    if last >= first:
        print("FAIL: the graft cannot learn even one fixed batch; gradients "
              "are not reaching it", file=sys.stderr)
        return 1

    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        save_graft(blocks, Path(tmp), {"smoke": True}, attn_blocks)
        snapshot = {k: v.clone() for k, v in graft_state(blocks, attn_blocks).items()}
        for p in trainable_params(model):
            p.data.zero_()
        load_graft(blocks, Path(tmp), attn_blocks)
        restored = graft_state(blocks, attn_blocks)
        bad = [k for k in snapshot if not torch.equal(snapshot[k], restored[k])]
        if bad:
            print(f"FAIL: save/load roundtrip lost {bad[:3]}", file=sys.stderr)
            return 1
    print(f"save/load roundtrip ok ({len(snapshot)} tensors)")
    return 0


# ------------------------------------------------------------------------ main
def build_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    p.add_argument("--layers", type=int, default=6,
                   help="upper blocks to graft (top 6; needs an A100 or 4-bit)")
    p.add_argument("--inter", type=int, default=0,
                   help="graft FFN width; 0 keeps the block's own MLP width "
                        "(capacity-preserving, ~113M floats/layer at 9728)")
    p.add_argument("--attn", dest="attn", action="store_true", default=True,
                   help="also graft complex-GQA attention (default on)")
    p.add_argument("--no-attn", dest="attn", action="store_false")
    p.add_argument("--force", action="store_true",
                   help="train even if the memory estimate says it will not fit")
    p.add_argument("--data", default=str(ROOT / "data/sft_train.jsonl"))
    p.add_argument("--eval", dest="eval_path",
                   default=str(ROOT / "data/sft_eval.jsonl"))
    p.add_argument("--out", default=str(ROOT / "out/graft"))
    p.add_argument("--load", default="", help="resume from a saved graft dir")
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--max-len", type=int, default=3072)
    p.add_argument("--keep-head", type=int, default=512,
                   help="prompt tokens kept when truncating (the rules live here)")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--lam-max", type=float, default=0.05)
    p.add_argument("--lam-warmup", type=int, default=20)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--eval-limit", type=int, default=30)
    p.add_argument("--max-new-tokens", type=int, default=96)
    p.add_argument("--ce-chunk", type=int, default=256,
                   help="width, in tokens, of the LM-loss chunks (0 = one "
                        "fused loss over the whole batch, which needs ~2 GB "
                        "more peak memory at 1024 tokens)")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--save-every", type=int, default=50,
                   help="checkpoint cadence in steps; 0 disables")
    p.add_argument("--keep-best", dest="keep_best", action="store_true",
                   default=True, help="also keep the best-EMA copy in <out>/best")
    p.add_argument("--no-best", dest="keep_best", action="store_false")
    p.add_argument("--parity-tol", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="")
    p.add_argument("--smoke", action="store_true",
                   help="run the loop on a tiny random model; no transformers")
    return p.parse_args(argv)


def _unbuffered_output() -> None:
    """In a notebook the process writes into a pipe, which Python block-buffers:
    the whole run's output can appear only when it exits. Line buffering makes
    every step visible as it happens, however the process was launched."""
    import os
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(line_buffering=True)
        except (AttributeError, ValueError):
            pass


def main(argv=None) -> int:
    _unbuffered_output()
    args = build_args(argv)
    if args.smoke:
        return smoke(args)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = pick_dtype(device)
    print(f"device {device} dtype {dtype}", flush=True)

    rows = load_rows(args.data, args.limit)
    if not rows:
        print(f"no rows in {args.data}", file=sys.stderr)
        return 1
    print(f"{len(rows)} SFT rows", flush=True)

    print(f"loading {args.model} on {device} ({dtype}) ...", flush=True)
    tok, model = load_model(args.model, device, dtype)
    model.config.use_cache = False
    base_gb = sum(p.numel() * p.element_size() for p in model.parameters()) / 2 ** 30
    print(f"base body: {base_gb:.1f} GB", flush=True)

    probe = collate(tok, rows[:2], args.max_len)
    probe = {k: v.to(device) for k, v in probe.items()}
    print("reference forward (no graft) ...", flush=True)
    with torch.no_grad():
        ref = logits_of(model(**probe)).float().cpu().clone()
    print("attaching grafts ...", flush=True)

    blocks = graft_upper_layers(model, n_layers=args.layers,
                                inter=args.inter or None)
    attn_blocks = (graft_attention_upper_layers(model, n_layers=args.layers)
                   if args.attn else [])
    # The grafts are fresh CPU tensors created *after* the body moved to the
    # GPU. Move them explicitly (weights stay fp32, which is how they train) or
    # the first matmul fails on a device mismatch. The lambda=0 probe below
    # cannot catch that: it returns the frozen output without running the graft.
    for block in [*blocks, *attn_blocks]:
        block.to(device)
    if blocks or attn_blocks:
        g = (blocks or attn_blocks)[0].graft
        print(f"graft parameters on {next(g.parameters()).device}", flush=True)
        with torch.no_grad():
            x = torch.randn(1, 8, g.hidden, device=device, dtype=dtype)
            for block in blocks:
                block.graft(x)
            for block in attn_blocks:
                block.graft(x, torch.arange(8, device=device).unsqueeze(0), None)
        print("graft self-check: forward ok at full length-free shape",
              flush=True)
    with torch.no_grad():
        now = logits_of(model(**probe)).float().cpu()
    diff = logit_parity(ref, now)
    print(f"lambda=0 logit parity: {diff:.3e} "
          f"(ffn layers={args.layers}, attention={'on' if args.attn else 'off'})",
          flush=True)
    del ref, now
    if diff > args.parity_tol:
        print("ABORT: the graft changed the model at lambda=0. A nonzero here "
              "means the surgery is wrong, not that tolerance is tight.",
              file=sys.stderr)
        return 2

    groups = [g for g in (blocks, attn_blocks) if g]
    if not preflight(groups, device, args.force, attn_blocks, args.max_len,
                     base_gb):
        return 3

    if args.load:
        load_graft(blocks, Path(args.load), attn_blocks)
        print(f"resumed graft from {args.load}")

    print("trainable:", json.dumps(graft_summary(model), indent=1), flush=True)
    describe_arch(model, blocks, attn_blocks)

    best = {"ema": float("inf"), "step": -1}

    def checkpoint(step: int, losses: list[float]) -> None:
        """A free Colab session dies without warning; the run must outlive it."""
        # Best-by-training-loss, not best-by-eval: a mid-run eval is ~100
        # generations on a T4, which costs more than the steps it would save.
        ema = sum(losses[-10:]) / len(losses[-10:])
        if args.keep_best and step >= args.save_every and ema < best["ema"]:
            best["ema"], best["step"] = ema, step
            # lam_max must travel with the tensors: `serve.py` reads a missing
            # lam_max as 0.0 and would gate the trained weights shut.
            save_graft(blocks, Path(args.out) / "best",
                       {"model_id": args.model, "layers": args.layers,
                        "inter": args.inter or None, "attn": bool(args.attn),
                        "lam_max": args.lam_max, "lr": args.lr,
                        "max_len": args.max_len,
                        "best": True, "step": step, "ema_loss": ema},
                       attn_blocks)
            print(f"  new best (ema {ema:.4f}) -> {args.out}/best", flush=True)
        if not args.save_every or (step + 1) % args.save_every:
            return
        save_graft(blocks, Path(args.out),
                   {"model_id": args.model, "layers": args.layers,
                    "inter": args.inter or None, "attn": bool(args.attn),
                    "lam_max": args.lam_max, "lr": args.lr,
                    "max_len": args.max_len,
                    "partial": True, "step": step,
                    "loss_last": sum(losses[-5:]) / len(losses[-5:])},
                   attn_blocks)
        print(f"  checkpoint -> {args.out} (step {step})", flush=True)

    try:
        losses = train(model, groups, batch_stream(rows, tok, args, device),
                       args, device, make_scaler(device, dtype), checkpoint,
                       n_rows=len(rows))
    except KeyboardInterrupt:
        save_graft(blocks, Path(args.out),
                   {"model_id": args.model, "layers": args.layers,
                    "inter": args.inter or None, "attn": bool(args.attn),
                    "lam_max": args.lam_max, "lr": args.lr,
                    "max_len": args.max_len,
                    "partial": True, "interrupted": True}, attn_blocks)
        print(f"\ninterrupted: partial graft saved -> {args.out}", file=sys.stderr)
        return 130

    metrics = {"parity": diff, "steps": args.steps,
               "loss_first": sum(losses[:10]) / len(losses[:10]),
               "loss_last": sum(losses[-10:]) / len(losses[-10:]),
               "lambda": args.lam_max, "layers": args.layers,
               "model_id": args.model, "data": str(args.data),
               "train_rows": len(rows)}
    if args.eval_path and Path(args.eval_path).exists():
        eval_rows = load_rows(args.eval_path)
        metrics["eval"] = evaluate(model, tok, eval_rows, args, device)
        print("eval:", json.dumps(metrics["eval"]))

    meta = {"model_id": args.model, "layers": args.layers,
            "inter": args.inter or None,
            "attn": bool(args.attn), "lam_max": args.lam_max, "lr": args.lr,
            "steps": args.steps, "max_len": args.max_len, "metrics": metrics,
            "note": "graft tensors only; load with the same --model/--layers"}
    save_graft(blocks, Path(args.out), meta, attn_blocks)
    print(f"saved graft -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
