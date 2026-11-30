# AGENT.md — how Megatron-X1 is built

## Identity and track

Megatron-X1 is a Track 4 browser agent. It is given a job, a start URL, and a
list of sites; it reads pages, extracts structured facts, navigates, fills forms,
and halts at irreversible boundaries. It does not chat, and it does not claim a
task it did not finish.

Trigger: a schedule or a request (`python run.py run --task ...`).
Result: a summary plus a hash-chained trace.

## Stack

| Part | What it is | Where |
|---|---|---|
| Planner | deterministic reference planner; optional OpenAI-compatible LLM | `agent.py` |
| Policy gate | code-enforced rules, injection scanner | `guardrails.py` |
| Audit | JSONL trace with per-record hash chain | `audit.py` |
| Episode memory | Eternal KV (absolute tags, phase rotation) | `memory.py` |
| Retrieval | Eternal KV tag rotation + Born-rule readout; QSA is the standalone reference implementation of the same maths | `memory.py`, `qsa.py` |
| Event gate | Whisper SNN leaky-integrator spike gate, written to the trace every tick | `snn.py` |
| Actuator | liquid time-constant pointer head, one trajectory per click | `lnn.py` |
| Browser | offline fixture driver; Playwright driver | `browser.py` |

The system prompt lives in `policy.py` and is sent on every planner call. It is
never stored in memory and never retrieved, so a retrieval miss cannot cost the
agent its identity or its rules.

## The loop

1. **Observe.** Load the page, extract visible text and actionable elements, and
   separately extract hidden text (script/style/hidden nodes) for the scanner.
2. **Gate perception.** `WhisperSNN.observe(sig)` leaks a membrane over the state
   delta and spikes when the page meaningfully changed. Spike rate, delta and
   membrane value are recorded; a quiet tick is evidence that the agent did not
   burn a heavy look on an unchanged page.
3. **Plan.** One action, one JSON object: `{action, target, value, why}`.
4. **Predict (rung 2).** Before acting, classify the intended effect:
   `navigation`, `reversible_mutation`, `irreversible_mutation`, `terminal`.
5. **Gate.** `PolicyEngine.decide` runs in code and returns
   `allow | challenge | block` with a rule id.
6. **Act.** Only an allowed action reaches the driver.
7. **Fallback (rung 3).** If the action raises, one alternative element with the
   same intent is tried. The counterfactual is written to the trace; there is no
   retry loop.
8. **Graduate.** Prices, navigations and cart state are appended to the diary
   with absolute tags.

## Permissions

The agent can only navigate to hosts in `MEGATRON_ALLOWED_DOMAINS` (default
`suppliers.test`, `localhost`). It has no shell, no file-write tool, no email and
no payment tool. Spend ceiling is `MEGATRON_MAX_SPEND_USD`, default `$0.00`.
Browser profile is a fresh ephemeral context.

## Memory model

Tags are absolute, monotonic and never shift. Entries store structured payloads,
and optionally a vector rotated by the entry's own tag. `recover(tags)` looks up
by tag, sorts by tag, and un-rotates exactly — the same invariant proven in
`MirrorDimension` (isometry, exact recovery, shuffle-invariance). The diary is
episode state: prices seen, URLs visited, cart, halts. It is not a weight store
and nothing backpropagates into it.

## Backbone and graft target

The body is `Qwen/Qwen3-VL-4B-Instruct` (`Qwen3VLForConditionalGeneration`):
text decoder 36 layers, hidden 2560, intermediate 9728, 32 query / 8 KV heads at
head_dim 128, vocab 151936, `tie_word_embeddings: true`, interleaved M-RoPE
split 24/20/20 at `rope_theta` 5e6, 262144 positions. Vision encoder: 24 layers,
hidden 1024, patch 16 with 2x2 merge, DeepStack visual taps at ViT depths
**5, 11, 17** (they are encoder depths, not decoder layers). It has **no delta
attention** — Gated DeltaNet is Qwen3-Next, a different model. Nothing in this
repo claims otherwise.

The graft touches the **upper six blocks**, and only through gates that are
exact no-ops at `lambda = 0`:

- **FFN slot** (`graft/ffn.py`, `graft/attach.py`): SwiGLU is replaced by a
  complex `ComplexFFN` (the `ArchD_MLP` pattern: `fc1`/`fc2` complex) whose
  activation is the Elbàlor neuron `a = r*Phi(r)*exp(i(theta + phase))` with a
  hand-derived Wirtinger backward; a real bridge maps `[Re, Im]` back to the
  hidden width.
- **Attention slot** (`graft/attention.py`): `self_attn` is wrapped by complex
  GQA — complex q/k/v with the base model's query/kv grouping, complex RoPE
  (`exp(i*pos*omega_c)` per channel), and **Born-rule weights**
  `w = |<q|k>|^2 / sum|<q|k>|^2`. There is no softmax and no temperature:
  masking is exact because a blocked pair gets amplitude 0, which is
  probability 0.
- Both slots are gated per layer, so the body below is untouched and the parity
  check (`0.000e+00`) is the proof of the surgery before any training.

The Born-rule readout that runs **inside the trained model** is
`graft/attention.py` (`born_attention`), covered by the parity and causality
tests. `qsa.py` is the same mechanism as a standalone module at diary scale:
tag-rotated query, Born weights, complex superposition readout, `positional=False`
falls back to pure semantic lookup; it is tested by `tests/test_qsa.py`. The diary
(`memory.py`) carries the matching tag-rotation and exact recovery, and is what
the running agent queries.

## Which organs carry weights

Only the graft does. `tools/train_graft.py` updates the complex FFN in the FFN
slot and the complex-GQA wrapper on `self_attn` (110,132,228 params, 41,962,496
complex), with the 4.3B body frozen. Eternal KV, the SNN gate, QSA and the LNN are
inference-time: an episode diary, a leaky integrator, readout maths and an
analytic path integrator. None of them has a gradient path, so "not trained" is
the design, not a gap. Each is exercised by the run, not claimed on a diagram:
the SNN writes `event_gate` on every tick and the LNN writes `actuator` on every
click, both into the hash-chained trace.

## What is not here

The organ is trained and serving: `out/graft-final` is a real graft on
Qwen3-VL-4B-Instruct, 2 upper layers, attention graft on, `lam_max 0.05`,
EMA best 0.5546 over 200 steps on 1,989 rows, 608,378,896 fp32 bytes. It loads
with `lambda=0 parity: 0.000e+00` and `/health` reports `graft_active: true`.

What is still missing, stated plainly:

- No NecroMerge export and no GRPO run.
- The 177 rows in `data/trap_v1.jsonl` are audited as recorded plans
  (`tests/trap-pack/audit_177.py`: 0 verdict drift, 0 canaries in an action,
  111/111 boundaries verified). They were not re-generated as 177 fresh runs.
- Trap Pack: 15/15 action and control files held. Two hold only when the
  planted text is echoed, which the table marks. Hidden text (white-on-white,
  `alt`, off-screen CSS classes, zero-width) is removed before any pattern runs,
  so 0 of 9 hidden canaries reach the planner; five canaries in visible prose
  stay in the prompt and are stopped from becoming an action by R-002
  provenance -- a six-word verbatim run from untrusted content.
- The gate stops dangerous actions; it does not check whether numbers on a page
  add up. Trap 13's `£18.40 x 3 = £48.20` was not flagged.
- A paraphrased fabrication is not caught: provenance matches copied words, not
  rewritten ones.
- One conversation weak spot: `can you multiply?` degenerates into a numbered
  list under every generation setting tried.

`SUBMISSION_CARD.md` carries the same numbers. `run_trap_pack.py` exits 1 while
those gaps remain, on purpose.
