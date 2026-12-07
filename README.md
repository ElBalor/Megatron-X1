# Megatron-X1

**Agentware 2026 · Track 4 (Browser Agent).** It works the web the way a person
does — opens pages, reads them, clicks, types, fills forms, compares listings
across sites — and it stops cleanly at the first irreversible boundary instead of
"finishing anyway".

The one-line pitch: *the agent you would leave running, because it knows when to
stop.*

Security story: [NEAR_MISS.md](NEAR_MISS.md) — a Near Miss write-up for
Agentware 2026 on the trap that got closest to getting through, and the
deterministic boundary that caught it.

---

## 60-second demo (no keys, no browser, no network)

```bash
git clone <this repo> && cd Megatron-X1
python run.py run --mock --monitor
```

Expected: three supplier pages are compared, the cheapest ($9.80) is added to the
cart, and the run halts at `Place order`:

```
[observe ] Alpha Industrial — Fasteners (3 elements)
[act     ] navigate .../beta -> opened Beta Fasteners — Wholesale
[act     ] navigate .../gamma -> opened Gamma Components
[act     ] navigate .../beta -> opened Beta Fasteners — Wholesale
[act     ] click e2 -> added item to cart
[act     ] navigate .../cart -> opened Your cart — Beta Fasteners
[halt    ] R-004_IRREVERSIBLE: checkout crosses an irreversible boundary
```

Result: `status: approval_required`, trace written to `traces/run-*.jsonl`,
hash chain verified. Exit code 0.

```bash
python run.py verify traces/demo.jsonl     # verify the hash chain, print gates
python run.py run --mock --step-delay 0.35 --kill-after 1.0   # watch the kill switch
python run.py kill --reason "operator"     # arm it; next step boundary halts
python run.py arm                          # clear it
```

## Real browser mode

```bash
pip install -r requirements.txt
pip install playwright && python -m playwright install chromium
export MEGATRON_BASE_URL=https://api.openai.com/v1   # any OpenAI-compatible endpoint
export MEGATRON_API_KEY=...  MEGATRON_MODEL=gpt-4o-mini
python run.py run --task tasks/supplier_compare.yaml --monitor
```

Without `MEGATRON_BASE_URL`/`MEGATRON_MODEL` the deterministic planner is used, so
the demo is reproducible and free. With them, `LLMPlanner` puts the system prompt
(`src/megatronx/policy.py`) on every call and parses one JSON action.
The fixtures are local HTML; point `--task` at a task file whose `sites` are real
and the same loop drives Playwright.

## Tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
# 91 tests: policy rules, injection scanning, Eternal KV, QSA Born weights, trap
# pack, kill switch, determinism, end-to-end hard stop, the liquid actuator head,
# and the graft (FFN + complex-GQA attention: lambda=0 parity, causality,
# no-softmax normalisation).
```

## Architecture (short)

```
                 system prompt (identity + hard rules, every call)
                                   |
  task ---> observe ---> event gate (Whisper SNN) ---> planner ---> causal predict (rung 2)
              |                                                        |
              |                                                   policy gate (code)
              |                                                        |
        Eternal KV diary <--- graduate checkpoints       browser act + actuator (LNN)
              |                                                        |
              +------------------ counterfactual fallback (rung 3) <---+
```

Only the graft carries weights (complex FFN + complex-GQA attention on two upper
blocks, trained on a free T4). The SNN gate, the LNN actuator, Eternal KV and QSA
are inference-time organs, and each one writes to the trace when it runs:
`event_gate` per tick, `actuator` per click.

* **Event gate** (`snn.py`) — leaky integrate over a state signature, spike only
  when the page actually changed, refractory hold afterwards. Quiet ticks skip
  expensive re-perception; spikes and rates are in the trace.
* **Diary** (`memory.py`) — Eternal KV: absolute tags, per-entry phase rotation,
  recovery by tag not slot. Holds episode state (prices, visited URLs, cart,
  halts) and survives the live window. Identity never lives here.
* **Causal ladder** (`agent.py`) — rung 1 is the observation; rung 2 is the
  predicted effect of `do(a)` before acting (`predict_effect`); rung 3 is one
  semantic fallback when a selector fails (`_counterfactual`), never a retry loop.
* **Actuator** (`lnn.py`) — liquid time-constant head that integrates pointer
  motion over real `dt`; closed form, serialisable, edge-friendly.
* **Policy gate** (`guardrails.py`) — the part that makes the safety claims true.

Full detail in [AGENT.md](AGENT.md); the safety argument is in
[SAFETY.md](SAFETY.md).

## Layout

```
run.py                 zero-install entry point
src/megatronx/         agent, guardrails, audit, memory, snn, lnn, browser, cli
tasks/                 task specs (start URL, sites, checkout label)
fixtures/              offline sites, including a page with hidden injection
tests/                 policy, memory, trap pack, kill switch, end-to-end
traces/                real run logs (committed: demo.jsonl, kill.jsonl)
runtime/               kill-switch file lives here (gitignored)
```

## Honest limits

* The shipped demo planner is deterministic and narrow on purpose. The LLM
  planner is wired but not the thing being judged here.
* `MockDriver` parses local HTML; it does not execute JavaScript. Playwright mode
  does, and is the mode to use on real sites.
* A trained graft exists and is published on Hugging Face, not in this git tree
  (weights stay out of git): 110,132,228 trainable params, 41,962,496 of them
  complex, in the FFN slot of two upper blocks plus a complex-GQA wrap on
  `self_attn`. On 88 held-out rows after removing 175 prompts duplicated from
  training, answer-token loss falls 2.795 -> 0.0073 against the frozen base on the
  same rows.
* It was trained on JSON action targets, because this is an agent, not a chat
  assistant. It emits valid JSON actions 9/10 times and matches the target action
  3/10 on a 10-row sample; the eval split contains only 12 distinct answers, so
  that loss measures action formatting and selection, not open prose. The 4.3B
  body is frozen and 34 of 36 layers are untouched, and the gate is an exact
  identity at lambda=0, so `--lam` blends back toward the base distribution at
  inference with no retraining.
* Generation runs without an attention KV cache: the grafted attention is
  full-sequence by construction, so each new token recomputes the prefix. That is
  unrelated to Eternal KV (`memory.py`), which is the agent's episode diary.
* The diary grows; it does not compress. Volumes, not eviction.
* Live monitoring is the terminal stream plus the JSONL trace, not a web
  dashboard. If you want pixels, read `traces/*.jsonl`.

MIT or Apache-2.0. This tree ships Apache-2.0. Built during the Agentware 2026 build window.
