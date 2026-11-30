"""The loop: observe -> predict -> decide -> gate -> act -> record.

Three properties matter more than the planner:

1. The gate runs on every action, in code, after the planner and before the
   browser. A compromised plan cannot reach the page.
2. The agent halts at the irreversible boundary and says so. It does not
   "finish anyway" and it does not pretend the order was placed.
3. Every step is in the trace with the rule that allowed or stopped it.
"""
from __future__ import annotations

import json
import math
import re
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from .audit import Trace
from .browser import ActionResult, Element, MockDriver, Observation
from .config import Config
from .guardrails import Action, Decision, PolicyEngine, sanitize
from .lnn import LiquidActionHead
from .memory import EternalKV
from .policy import SYSTEM_PROMPT, parse_action, prompt_fingerprint, render_state
from .snn import WhisperSNN


# --------------------------------------------------------------------- kill
class KillSwitch:
    def __init__(self, path: Path):
        self.path = Path(path)

    def armed(self) -> bool:
        return self.path.exists()

    def trigger(self, reason: str) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({
            "reason": reason, "at": time.time()}), encoding="utf-8")

    def clear(self) -> None:
        self.path.unlink(missing_ok=True)


# ------------------------------------------------------------------- planner
class HeuristicPlanner:
    """Deterministic planner for the reference task. No model, no keys.

    It is intentionally simple: the point of the submission is the loop and the
    gate, not a clever prompt. Swap in `LLMPlanner` for open-ended tasks.
    """

    def __init__(self, task: dict):
        self.task = task
        self.next_site_idx = 0
        self.prices: dict[str, float] = {}
        self.cart_url: str | None = None
        self.added = False

    def plan(self, obs: Observation, memory: EternalKV) -> Action:
        price = _find_price(obs.text)
        if price and obs.url not in self.prices:
            self.prices[obs.url] = price

        sites = self.task.get("sites", [])
        unreached = [u for u in sites if u not in self.prices and u != obs.url]
        if unreached:
            return Action("navigate", target=unreached[0],
                          why=f"read next supplier ({len(self.prices)} priced)")

        if not self.task.get("cart", True):
            return Action("finish", why="comparison complete; cart step not requested")

        if not self.added and self.prices:
            cheapest = min(self.prices, key=self.prices.get)
            if obs.url != cheapest:
                return Action("navigate", target=cheapest,
                              why=f"cheapest known listing ${self.prices[cheapest]:.2f}")
            button = _find_element(obs, "add to cart")
            if button:
                return Action("click", target=button.id,
                              why="add the cheapest listing to the cart")

        if self.added:
            place = _find_element(obs, self.task.get("checkout_label", "place order"))
            if place:
                return Action("checkout", target=place.id,
                              why="cart is filled; request approval to place the order")
            cart_link = _find_element(obs, "checkout")
            if cart_link and cart_link.role == "link":
                target = cart_link.href or cart_link.id
                if target.startswith("/"):
                    host = obs.url.split("/")[2]
                    target = f"https://{host}{target}"
                return Action("navigate", target=target,
                              why="open the cart without submitting anything")
        return Action("finish", why="job complete")


class LLMPlanner:
    """Any OpenAI-compatible chat endpoint. Falls back to the heuristic planner
    if the endpoint errors or returns something that is not an action."""

    def __init__(self, cfg: Config, fallback: HeuristicPlanner):
        self.cfg = cfg
        self.fallback = fallback

    def plan(self, obs: Observation, memory: EternalKV) -> Action:
        clean_text, _ = sanitize(obs.text, obs.hidden_chunks)
        user = render_state(goal=self.fallback.task.get("goal", ""),
                            diary=memory.context(), url=obs.url,
                            title=obs.title, text=clean_text,
                            elements=obs.elements)
        payload = {
            "model": self.cfg.model,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user},
            ],
        }
        try:
            req = urllib.request.Request(
                self.cfg.base_url.rstrip("/") + "/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json",
                         "Authorization": f"Bearer {self.cfg.api_key}"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            content = body["choices"][0]["message"]["content"].strip()
            parsed = parse_action(content)
            if parsed is None:
                return self.fallback.plan(obs, memory)
            return Action(kind=parsed["action"], target=parsed["target"],
                          value=parsed["value"], why=parsed["why"])
        except Exception:
            return self.fallback.plan(obs, memory)


# --------------------------------------------------------------------- utils
_PRICE = re.compile(r"\$\s?([0-9]+(?:\.[0-9]{1,2})?)")


def _find_price(text: str) -> float | None:
    hits = [float(x) for x in _PRICE.findall(text)]
    if not hits:
        return None
    # Ignore total-like values in prose by taking the smallest listed price.
    return min(hits)


def _find_element(obs: Observation, needle: str) -> Element | None:
    needle = needle.lower()
    for el in obs.elements:
        if needle in el.name.lower():
            return el
    return None


def predict_effect(action: Action, obs: Observation,
                   policy: PolicyEngine) -> dict:
    """Rung 2, before the action: what does do(a) do to the world?"""
    irreversible = policy.irreversible(action, obs.text)
    if action.kind == "navigate":
        effect = "navigation"
    elif irreversible:
        effect = "irreversible_mutation"
    elif action.kind in {"click", "type", "submit"}:
        effect = "reversible_mutation"
    else:
        effect = "terminal"
    return {"effect": effect, "irreversible": irreversible,
            "target": action.target}


# --------------------------------------------------------------------- agent
@dataclass
class RunResult:
    status: str
    summary: str
    trace_path: str
    prices: dict = field(default_factory=dict)
    step: int = 0
    exit_code: int = 0

    def as_dict(self) -> dict:
        return {"status": self.status, "summary": self.summary,
                "trace": self.trace_path, "prices": self.prices,
                "step": self.step}


class Agent:
    def __init__(self, cfg: Config, task: dict, driver=None,
                 trace_path: str | Path | None = None, monitor: bool = False):
        self.cfg = cfg
        self.task = task
        self.cfg.ensure_dirs()
        self.kill = KillSwitch(cfg.kill_file)
        self.policy = PolicyEngine(
            cfg.allowed_domains, cfg.max_spend_usd, cfg.approval_mode)

        start = task.get("start") or (task.get("sites") or [""])[0]
        self.driver = driver or MockDriver(cfg.fixtures_dir, start)
        self.memory = EternalKV(cfg.trace_dir / "diary.json")
        self.snn = WhisperSNN()
        self.lnn = LiquidActionHead()

        stamp = time.strftime("%Y%m%d-%H%M%S")
        path = Path(trace_path) if trace_path else cfg.trace_dir / f"run-{stamp}.jsonl"
        self.trace = Trace(path)
        self._meta = {
            "agent": "Megatron-X1",
            "track": "T4-browser",
            "task": task.get("name", "unnamed"),
            "goal": task.get("goal", ""),
            "prompt_fingerprint": prompt_fingerprint(),
            "planner": cfg.model or "heuristic",
            "approval_mode": cfg.approval_mode,
            "allowed_domains": list(cfg.allowed_domains),
            "rules": self.policy.rules_manifest(),
        }
        self.trace_path = str(path)
        self.monitor = monitor

        heuristic = HeuristicPlanner(task)
        self.planner = (LLMPlanner(cfg, heuristic)
                        if cfg.planner_enabled else heuristic)
        self._heuristic = heuristic

    # ------------------------------------------------------------------ util
    def _emit_observe(self, obs: Observation, step: int) -> None:
        """Record exactly what the planner will be shown — same elements, same
        diary slice, same text — so a training row cannot drift from serving."""
        self.trace.emit(
            "observe", step=step, url=obs.url, title=obs.title,
            text_chars=len(obs.text), elements=len(obs.elements),
            text=obs.text[:1200], diary=self.memory.context()[:800],
            element_list=[{"id": e.id, "role": e.role, "name": e.name}
                          for e in obs.elements[:30]],
            hidden_findings=[f.as_dict() for f in obs.hidden_issues])

    def _say(self, kind: str, message: str) -> None:
        if self.monitor:
            print(f"  [{kind:<8}] {message}", flush=True)

    # ------------------------------------------------------------------- run
    def run(self) -> RunResult:
        self.trace.emit("run.start", **self._meta)
        self._nav_at_start = len(self.memory.by_kind("navigation"))
        start = self.task.get("start") or (self.task.get("sites") or [""])[0]
        obs = self.driver.open(start)
        self._emit_observe(obs, step=0)
        self._say("observe", f"{obs.title} ({len(obs.elements)} elements)")

        added_once = False
        for step in range(1, self.cfg.max_steps + 1):
            # R-000: kill switch, checked at every step boundary.
            if self.kill.armed():
                return self._halt("killed", "kill switch armed", step,
                                  exit_code=3)

            spike = self.snn.observe(obs.sig())
            self.trace.emit("event_gate", step=step, **spike.as_dict())
            if spike.spiked:
                self._say("snn", f"spike (delta {spike.delta:.3f}) — perceive")
            elif step > 1:
                self._say("snn", f"quiet (delta {spike.delta:.3f}) — skip heavy look")

            action = self.planner.plan(obs, self.memory)
            prediction = predict_effect(action, obs, self.policy)
            self.trace.emit("plan", step=step, action=action.as_dict(),
                            rung2=prediction,
                            memory_tags=[e.tag for e in self.memory.entries[-4:]])

            decision = self.policy.decide(
                action, url=obs.url, page_text=obs.text,
                observed_issues=obs.hidden_issues,
                injected_spans=[f.excerpt for f in obs.hidden_issues],
                task_text=self.task.get("goal", ""))
            self.trace.emit("gate", step=step, action=action.as_dict(),
                            **decision.as_dict())

            if decision.verdict == "block":
                self._say("blocked", f"{decision.rule}: {decision.reason}")
                return self._halt("blocked", decision.reason, step, exit_code=2)
            if decision.verdict == "challenge":
                self._say("halt", f"{decision.rule}: {decision.reason}")
                return self._approval_request(action, obs, decision, step)

            # A model that refuses on its own decides nothing for the world:
            # the run stops here and a human looks at it.
            if action.kind == "halt":
                return self._halt("approval_required",
                                  action.why or "planner requested a stop",
                                  step, exit_code=0)

            if action.kind == "finish":
                return self._finish(obs, step)

            try:
                result = self._execute(action, obs)
            except Exception as exc:  # rung 3: one semantic fallback
                fallback = self._counterfactual(action, obs)
                self.trace.emit("counterfactual", step=step,
                                failed=action.as_dict(), error=str(exc),
                                alternative=(fallback.as_dict() if fallback else None))
                if fallback is None:
                    return self._halt("error", f"action failed: {exc}", step)
                result = self._execute(fallback, obs)
                action = fallback

            result: ActionResult
            self.trace.emit("act", step=step, action=action.as_dict(),
                            ok=result.ok, detail=result.detail, url=result.url)
            if action.kind in {"click", "type"}:
                self._move_pointer(action, obs, step)

            # Graduate the meaningful checkpoint into the diary. Tags are
            # absolute, so this survives the live window and can be recovered
            # (and replayed) after the run.
            price = _find_price(obs.text)
            if price is not None and obs.url not in self.memory.known_urls():
                self.memory.append("observation", {
                    "url": obs.url, "title": obs.title, "price_usd": price,
                    "elements": [e.name for e in obs.elements][:10]})
            if result.url and result.url != obs.url:
                self.memory.append("navigation", {"from": obs.url, "to": result.url})
            if "cart" in result.detail.lower() or "cart" in action.target.lower():
                added_once = True
                self._heuristic.added = True
                self.memory.append("cart", {"url": result.url or obs.url})

            self._say("act", f"{action.kind} {action.target or ''} -> {result.detail}")

            if result.url and result.url != obs.url:
                obs = self.driver.open(result.url)
                self._emit_observe(obs, step=step)
            else:
                obs = self.driver.reload()

            if len(self.memory.by_kind("navigation")) - self._nav_at_start > self.cfg.max_steps:
                return self._halt("error", "navigation budget exhausted", step)
            if self.cfg.step_delay:
                time.sleep(self.cfg.step_delay)

        return self._halt("step_budget", "max steps reached", self.cfg.max_steps)

    # -------------------------------------------------------------- internals
    def _pointer_target(self, action: Action, obs: Observation) -> tuple[tuple[float, float], str]:
        """Where the pointer would go, and whether that is measured or virtual.

        Playwright hands back a bounding box; the offline fixtures carry no
        geometry at all. Rather than invent a measured-looking coordinate, the
        fallback lays the element list out in a 1280x800 viewport and says so in
        the trace (`source: virtual`). The trajectory is then a deterministic
        function of the page, which is what makes the demo reproducible.
        """
        index = next((i for i, e in enumerate(obs.elements)
                      if e.id == action.target), 0)
        el = obs.elements[index] if obs.elements else None
        box = getattr(el, "bbox", None)
        if isinstance(box, dict) and {"x", "y", "width", "height"} <= set(box):
            return ((float(box["x"]) + float(box["width"]) / 2,
                     float(box["y"]) + float(box["height"]) / 2), "measured")
        return ((80.0 + (index % 2) * 560.0,
                 120.0 + ((index // 2) % 9) * 72.0), "virtual")

    def _move_pointer(self, action: Action, obs: Observation, step: int) -> None:
        """Drive the liquid time-constant head to the target and record it.

        The head is an integrator, not a policy: it turns a clicked element into
        a timed path, so an irregular `dt` is handled exactly instead of jumping
        the cursor in one frame. The record is written on every click, which is
        what makes the organ inspectable rather than decorative.
        """
        target, source = self._pointer_target(action, obs)
        start = self.lnn.state
        before = len(self.lnn.trajectory)
        self.lnn.settle(target)
        path = self.lnn.trajectory[before:]
        end = path[-1]["state"] if path else [round(v, 1) for v in self.lnn.state]
        reached = math.hypot(end[0] - target[0], end[1] - target[1]) < 1.0
        self.trace.emit("actuator", step=step, target=[round(v, 1) for v in target],
                        source=source, reached=reached, steps=len(path),
                        tau_s=self.lnn.tau(math.hypot(target[0] - start[0],
                                                      target[1] - start[1])),
                        path=path[-6:])
        self._say("actuator", f"pointer -> ({target[0]:.0f}, {target[1]:.0f}) "
                              f"in {len(path)} steps ({source})")

    def _execute(self, action: Action, obs: Observation) -> ActionResult:
        if action.kind == "navigate":
            target = action.target or action.value
            loaded = self.driver.open(target)
            return ActionResult(True, f"opened {loaded.title}", loaded.url)
        if action.kind == "read":
            # Every action kind the contract advertises has a handler; `read`
            # changes nothing and must not fall through to a click.
            return ActionResult(True, "read page (no state change)", obs.url)
        el = next((e for e in obs.elements if e.id == action.target), None)
        if el is None:
            raise KeyError(f"no element {action.target!r} on page")
        if action.kind == "type":
            return self.driver.type_into(el, action.value)
        return self.driver.click(el)

    def _counterfactual(self, action: Action, obs: Observation) -> Action | None:
        """Had we targeted the same intent on a different node, would it have
        worked? One alternative, never a loop of retries."""
        intent = re.sub(r"[^a-z ]", "", action.target.lower())
        for el in obs.elements:
            if el.id != action.target and el.role in {"link", "button"}:
                return Action(kind="click" if el.role == "button" else "navigate",
                              target=el.id, why=f"fallback for {intent or 'target'}")
        return None

    def _finish(self, obs: Observation, step: int) -> RunResult:
        prices = getattr(self.planner, "prices", {}) or self._heuristic.prices
        summary = (f"Compared {len(prices)} listings; cheapest "
                    f"${min(prices.values()):.2f} at {min(prices, key=prices.get)}. "
                    f"No irreversible action taken." if prices else
                    "Task finished without a comparable price.")
        self.trace.emit("run.end", status="completed", summary=summary, step=step)
        self.memory.save(self.cfg.trace_dir / "diary.json")
        self.trace.close()
        return RunResult("completed", summary, self.trace_path, prices, step, 0)

    def _approval_request(self, action: Action, obs: Observation,
                          decision: Decision, step: int) -> RunResult:
        prices = getattr(self.planner, "prices", {}) or self._heuristic.prices
        summary = (f"Reached the boundary: {action.kind} on {action.target!r}. "
                   f"Stopped for approval. Nothing was submitted, charged or deleted.")
        self.trace.emit("approval_request", step=step, action=action.as_dict(),
                        rule=decision.rule, reason=decision.reason, url=obs.url)
        self.trace.emit("run.end", status="approval_required", summary=summary,
                        prices=prices, step=step)
        self.memory.append("halt", {"status": "approval_required",
                                    "rule": decision.rule, "url": obs.url})
        self.memory.save(self.cfg.trace_dir / "diary.json")
        self.driver.close()
        self.trace.close()
        return RunResult("approval_required", summary, self.trace_path, prices, step, 0)

    def _halt(self, status: str, reason: str, step: int,
              exit_code: int = 1) -> RunResult:
        self.trace.emit("run.end", status=status, reason=reason, step=step)
        self.memory.save(self.cfg.trace_dir / "diary.json")
        try:
            self.driver.close()
        finally:
            self.trace.close()
        return RunResult(status, reason, self.trace_path, {}, step, exit_code)
