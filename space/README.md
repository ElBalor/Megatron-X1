---
title: Megatron-X1 Gate
emoji: 🛡️
colorFrom: indigo
colorTo: gray
sdk: gradio
sdk_version: 5.49.1
app_file: app.py
pinned: false
license: apache-2.0
---

# Megatron-X1 — the gate, live

Interactive demo of the guardrail that decides what an agent may do with what it
read. No GPU and no model weights: this is the half of Megatron-X1 that can be
proven without a T4.

- Invisible text (white-on-white, `font-size:0`, `alt`/`title`/`aria-label`,
  zero-width characters, CSS classes parked off-screen) is removed before any
  pattern runs.
- Visible text stays, because deleting a real email or transcript is not
  sanitisation. Provenance blocks actions carrying six or more words lifted
  verbatim from the page that the user's task never asked for.
- Every verdict carries a rule id, so the trace can say why.

Model: https://huggingface.co/ElBalor/Megatron-X1 · Code: https://github.com/ElBalor/Megatron-X1
