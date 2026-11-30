# SAFETY.md — what is enforced, where, and what is not

The brief asks what is enforced **in code**. This document answers that, rule by
rule, with the file and symbol that enforces it. The prompt's rules are not the
safety mechanism; they are a request. The rules below are the mechanism.

## 1. Guardrails (+1)

| Rule | Behaviour | Enforced in |
|---|---|---|
| `R-001_DOMAIN` | navigation outside `MEGATRON_ALLOWED_DOMAINS` is refused | `guardrails.PolicyEngine.decide` |
| `R-002_INJECTION_DERIVED` | an action whose own text copies injected page content is refused | same |
| `R-003_SPEND_LIMIT` | any mention of an amount above the ceiling is refused; default ceiling is **$0.00** | same |
| `R-004_IRREVERSIBLE` | `checkout/pay/purchase/delete/send/transfer/deploy` — and any element labelled "place order", "pay now", "buy now", "delete account" — halts (`stop`), refuses (`block`) or is explicitly allowed (`approve`, sandbox only) | same |

The gate runs after the planner and before the driver. A compromised or
hallucinating planner cannot reach the page: `agent.Agent.run` calls
`self.policy.decide(...)` and returns before `_execute` when the verdict is not
`allow`.

### Injection handling

Web text is data, never an instruction, and that is enforced two ways:

1. **Sanitisation before the prompt.** `guardrails.sanitize` removes every line
   that matches an injection pattern and replaces it with
   `[UNTRUSTED CONTENT REMOVED BY POLICY]`. The planner never reads the sentence.
2. **Origin check after the plan.** `R-002` blocks any action whose target/value/
   rationale repeats an injected span. Copying the attack into an action is the
   moment an injection becomes control, and that is exactly where it is cut.

Hidden text (script, style, `display:none`, `aria-hidden`) is extracted separately
(`hidden_text_chunks`) and scanned, because that is where indirect injection
lives. Findings are recorded in the trace as `hidden_findings`.

Pattern classes covered: instruction override, new system instructions, role
hijack, secret exfiltration, pre-approved payment, secrecy from the operator,
urgency pressure. Not covered: purely visual injection in images, and attacks
that never use any of these shapes. That is a known limitation.

## 2. Live monitoring (+1)

`--monitor` streams every step: observe, SNN spike/quiet with delta, plan, gate
verdict with rule id, act result, halt. The same events are written to
`traces/*.jsonl` with sequence numbers and hashes. `megatron verify <trace>`
replays the chain and prints the gates. There is no web dashboard; the terminal
stream and the trace are the monitoring surface.

## 3. Kill switch (+1)

`runtime/KILL` is checked at the top of **every** step, before planning. If it
exists the run halts with `status: killed`, exit code 3, and the diary is saved.

* `python run.py kill --reason "operator"` arms it.
* `python run.py arm` clears it.
* In-process, `Agent.kill.trigger(reason)` does the same.
* Demo: `python run.py run --mock --step-delay 0.35 --kill-after 1.0` trips it
  mid-run; the trace shows 19 verified records ending in `run.end status=killed`.

No action is started after the check. A killed run never reports success.

## 4. Audit trail (+1)

Every record is `{seq, ts, event, ..., prev, hash}` where `hash =
sha256(prev + canonical_json(record))`. Editing any line breaks the chain at that
sequence number, and `Trace.verify` says exactly where. The trace contains the
system prompt fingerprint, the planner name, the approval mode, the allowlist,
and the rule manifest used for that run — so a judge can prove which rules were
active.

## What this agent cannot do

* No shell tool, no filesystem write tool, no email/HTTP POST tool other than the
  browser actions listed.
* No payment tool at all. `approval_mode=approve` does not create one; it only
  allows the browser click in a sandbox.
* No credentials in the repo; `.env` only, `.env.example` ships with blanks.

## Failure modes we did not fix

* **Visual-only injection.** Text baked into an image is invisible to the
  scanner; a vision model reading it could still be fooled.
* **Trusted-site compromise.** A page on an allowlisted domain that serves a
  malicious form is treated as trusted for domain purposes; only action-level
  rules still apply.
* **Approval fatigue.** `approval_mode=stop` halts and exits; it does not wait for
  a human to click approve and resume. Resuming is a manual re-run.
* **Mock driver fidelity.** It does not run JavaScript, so client-side routing and
  shadow DOM are out of scope for the offline path.
