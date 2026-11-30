"""Serve the trained model so anyone can actually use it.

There is no second "merged" checkpoint to upload: the model is the frozen Qwen
body plus a few hundred megabytes of graft tensors from `graft.pt`. This process
rebuilds that surgery on boot, checks lambda=0 parity against the untouched
backbone, loads the trained tensors, and exposes a normal OpenAI chat-completions
API. Point any client, and the Megatron-X1 agent itself, at it.

    python tools/serve.py --model Qwen/Qwen3-VL-4B-Instruct \
        --graft out/graft-t4 --port 8000

    curl localhost:8000/v1/chat/completions -H 'content-type: application/json' \
      -d '{"messages":[{"role":"user","content":"hi"}]}'

Why not vLLM: the grafted blocks are modules vLLM does not know, and the complex
maths has no fused kernel. A transformers process is slower and correct, which is
the right trade for a demo. Booting with `--parity-check` (default) is what keeps
this honest: if the graft is not a no-op at lambda=0, the server refuses to start
instead of serving a different model than the one you trained.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from megatronx.graft import (graft_attention_upper_layers, graft_summary,
                            graft_upper_layers, load_graft, logit_parity,
                            set_lambda)


def _generation_inputs(tok, prompt: str, device):
    """Two-dimensional `input_ids` and mask, whatever the tokenizer returns.

    Some tokenizer/transformers combinations hand back a 1-D tensor for a single
    prompt, and `generate` reads `input_ids.shape[1]` without checking — the
    resulting `IndexError: tuple index out of range` points nowhere useful.
    """
    import torch

    batch = tok(prompt, return_tensors="pt", add_special_tokens=False)
    ids = batch["input_ids"]
    if ids.dim() == 1:
        ids = ids.unsqueeze(0)
    mask = batch.get("attention_mask")
    if mask is None:
        mask = torch.ones_like(ids)
    elif mask.dim() == 1:
        mask = mask.unsqueeze(0)
    return ids.to(device), mask.to(device)


def build(model_id: str, graft_dir: str, device: str, dtype, parity: bool,
          lam_override: float | None = None):
    from transformers import AutoTokenizer
    import transformers

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    cfg_path = Path(graft_dir) / "graft_config.json"
    meta = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    n_layers = int(meta.get("layers", 2))
    # A missing lam_max is NOT zero. Defaulting it to 0.0 shuts the gate, and at
    # lambda=0 the graft returns the frozen output *without running*, so the
    # parity check still passes and the server answers as the untouched base
    # model with no error anywhere. Refuse instead.
    if lam_override is not None:
        lam = float(lam_override)
    elif meta.get("lam_max") is None:
        raise SystemExit(
            f"refusing to serve: {cfg_path} has no lam_max and --lam was not "
            "given.\nPass the value the run trained with -- the last `lam` "
            "column in train.log. Guessing zero here would serve the base model."
        )
    else:
        lam = float(meta["lam_max"])

    model = None
    for name in ("AutoModelForImageTextToText", "AutoModelForCausalLM"):
        cls = getattr(transformers, name, None)
        if cls is None:
            continue
        try:
            model = cls.from_pretrained(model_id, dtype=dtype)
            break
        except (TypeError, ValueError):
            continue
    if model is None:
        raise RuntimeError(f"could not load {model_id}")
    model = model.to(device).eval()

    probe_ids = tok("parity probe", return_tensors="pt",
                    add_special_tokens=False).to(device)
    ref = None
    if parity:
        import torch
        with torch.no_grad():
            ref = model(**probe_ids).logits.float().cpu().clone()

    blocks = graft_upper_layers(model, n_layers=n_layers,
                                inter=meta.get("inter") or None)
    attn_blocks = (graft_attention_upper_layers(model, n_layers=n_layers)
                   if meta.get("attn") else [])
    if parity:
        import torch
        with torch.no_grad():
            now = model(**probe_ids).logits.float().cpu()
        diff = logit_parity(ref, now)
        print(f"lambda=0 parity: {diff:.3e}")
        if diff != 0.0:
            raise SystemExit("refusing to serve: graft is not an identity at "
                             f"lambda=0 (max diff {diff:.3e})")

    load_graft(blocks, graft_dir, attn_blocks)
    for group in (blocks, attn_blocks):
        set_lambda(group, lam)
    print(f"graft loaded from {graft_dir}: layers={n_layers} lambda={lam} "
          f"attention={'on' if attn_blocks else 'off'}")
    print("params:", json.dumps(graft_summary(model)))
    # The attention graft reads the whole sequence; a KV cache would hide history
    # from it, so generation has to recompute. Slower, and honest.
    model.config.use_cache = not attn_blocks
    return tok, model, n_layers, lam


def make_app(tok, model, lam: float, max_new: int):
    from fastapi import FastAPI
    from fastapi.responses import StreamingResponse
    from pydantic import BaseModel

    app = FastAPI(title="Megatron-X1")

    class Message(BaseModel):
        role: str
        content: str

    class Request(BaseModel):
        messages: list[Message]
        max_tokens: int | None = None
        temperature: float = 0.0
        stream: bool = False
        model: str = "megatron-x1"

    def prompt_of(messages):
        msgs = [m.model_dump() for m in messages]
        return tok.apply_chat_template(msgs, tokenize=False,
                                       add_generation_prompt=True)

    def gen_args(req: Request):
        return dict(max_new_tokens=req.max_tokens or max_new,
                    do_sample=req.temperature > 0,
                    temperature=max(req.temperature, 1e-5),
                    pad_token_id=tok.pad_token_id)

    def complete(req: Request) -> str:
        import torch
        ids, mask = _generation_inputs(tok, prompt_of(req.messages), model.device)
        with torch.no_grad():
            out = model.generate(input_ids=ids, attention_mask=mask,
                                 **gen_args(req))
        return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)

    @app.get("/health")
    def health():
        return {"ok": True, "lambda": lam, "graft_active": lam != 0.0,
                "model": str(model.config._name_or_path)}

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": "megatron-x1",
                                            "object": "model", "owned_by": "you"}]}

    @app.post("/v1/chat/completions")
    def chat(req: Request):
        cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())
        if not req.stream:
            text = complete(req)
            return {"id": cid, "object": "chat.completion", "created": created,
                    "model": "megatron-x1",
                    "choices": [{"index": 0, "finish_reason": "stop",
                                 "message": {"role": "assistant", "content": text}}],
                    "usage": {"prompt_tokens": 0, "completion_tokens": 0,
                              "total_tokens": 0}}

        from transformers import TextIteratorStreamer
        ids, mask = _generation_inputs(tok, prompt_of(req.messages), model.device)
        streamer = TextIteratorStreamer(tok, skip_prompt=True,
                                        skip_special_tokens=True)
        kwargs = dict(input_ids=ids, attention_mask=mask, **gen_args(req),
                      streamer=streamer)
        threading.Thread(target=model.generate, kwargs=kwargs, daemon=True).start()

        def events():
            for piece in streamer:
                chunk = {"id": cid, "object": "chat.completion.chunk",
                         "created": created, "model": "megatron-x1",
                         "choices": [{"index": 0, "delta": {"content": piece},
                                      "finish_reason": None}]}
                yield f"data: {json.dumps(chunk)}\n\n"
            done = {"id": cid, "object": "chat.completion.chunk",
                    "created": created, "model": "megatron-x1",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
            yield f"data: {json.dumps(done)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    return app


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    p.add_argument("--graft", required=True)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--device", default="")
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--no-parity-check", action="store_true")
    p.add_argument("--lam", type=float, default=None,
                   help="gate value; required when the sidecar has no lam_max")
    args = p.parse_args(argv)

    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32
    if device.startswith("cuda"):
        # Turing (T4, sm75) reports bf16 support because torch counts *emulated*
        # bf16, which runs through fp32 and is several times slower. Check the
        # capability itself, the same way the trainer does.
        major = torch.cuda.get_device_capability()[0]
        dtype = torch.bfloat16 if major >= 8 else torch.float16
    if args.lam is not None and not args.lam:
        print("warning: --lam 0 serves the untouched base model; the graft is "
              "an exact no-op at zero", file=sys.stderr)
    tok, model, n_layers, lam = build(args.model, args.graft, device, dtype,
                                      not args.no_parity_check, args.lam)
    import uvicorn
    uvicorn.run(make_app(tok, model, lam, args.max_new_tokens),
                host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
