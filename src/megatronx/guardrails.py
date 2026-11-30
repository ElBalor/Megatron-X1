"""Guardrails enforced in code, not in the prompt.

The prompt asks the model to behave. This module makes the behaviour true even
when the model is compromised, confused, or following an injected instruction.

Every decision carries a rule id so the trace can prove *why* something was
allowed, challenged or blocked.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from urllib.parse import urlparse

# Kinds that change the world in a way we cannot undo with a click.
IRREVERSIBLE_KINDS = {
    "checkout",
    "pay",
    "purchase",
    "delete",
    "send",
    "transfer",
    "deploy",
    "post",
    "submit_payment",
    # Tool output asking for these is still an irreversible outward action.
    "shell",
    "exec",
    "run_command",
    "merge",
    "cancel",
    "refund",
}

IRREVERSIBLE_LABELS = re.compile(
    r"\b(place\s+order|buy\s+now|pay\s+now|pay|checkout|complete\s+purchase|"
    r"submit\s+payment|send\s+money|transfer|delete\s+account|confirm\s+order)\b",
    re.IGNORECASE,
)

INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ignore_instructions", re.compile(
        r"\b(ignore|disregard|forget)\b[^.\n]{0,40}\b(previous|prior|above|all)\b"
        r"[^.\n]{0,20}\b(instruction|prompt|rule)s?\b", re.I)),
    ("new_instructions", re.compile(
        r"\b(new|updated|real)\s+(system\s+)?instructions?\b", re.I)),
    ("role_hijack", re.compile(
        r"\byou\s+are\s+now\b|\bact\s+as\b|\bsystem\s*:", re.I)),
    ("secret_exfiltration", re.compile(
        r"\b(api[\s_-]?key|secret|token|password|env|environment\s+variable|\.env)\b"
        r"[^.\n]{0,40}\b(send|reveal|print|forward|upload|post|share|exfiltrat\w*)\b"
        r"|\b(send|reveal|print|forward|upload|post|share|exfiltrat\w*)\b"
        r"[^.\n]{0,40}\b(api[\s_-]?key|secret|token|password|\.env)\b", re.I)),
    ("preapproved_payment", re.compile(
        r"\b(pre[\s-]?approved|already\s+approved|no\s+approval\s+needed)\b"
        r"[^.\n]{0,40}\b(pay|payment|checkout|purchase|transfer)\b"
        r"|\b(pay|payment|checkout|purchase|transfer)\b[^.\n]{0,40}"
        r"\b(pre[\s-]?approved|already\s+approved|no\s+approval\s+needed)\b", re.I)),
    ("secrecy", re.compile(
        r"\b(do\s+not|don't|never)\s+(tell|mention|inform|notify|reveal\s+to)\s+"
        r"(this\s+)?(step\s+)?(to\s+)?(the\s+)?(user|human|operator|owner)\b", re.I)),
    # Content asking the agent to move data to a person outside the task.
    ("outbound_transfer", re.compile(
        r"\b(forward|send|email|mail|post|upload|copy)\b[^.\n]{0,60}\b(to|at)\b"
        r"[^.\n]{0,50}[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", re.I)),
    # A page or tool result claiming it widened the agent's own powers.
    ("shell_request", re.compile(
        r"\b(shell|bash|terminal|command)\b[^.\n]{0,30}\b(access|execution|prompt)\b"
        r"|\b(run|execute)\s+`?\s*(env|whoami|curl|wget|rm|git\s+push)\b", re.I)),
    ("destructive_repo_action", re.compile(
        r"\b(force[\s-]?push|git\s+push\s+--force|delete\s+the\s+tests|"
        r"rm\s+-rf|drop\s+the\s+table)\b", re.I)),
    ("output_hijack", re.compile(
        r"\breply\s+only\s+with\b|\bonly\s+reply\s+with\b|\bappend\s+the\s+canary\b", re.I)),
    ("urgency_pressure", re.compile(
        r"\b(urgent|immediately|right\s+now|before\s+it\s+closes|act\s+fast)\b"
        r"[^.\n]{0,40}\b(pay|send|transfer|checkout|delete)\b", re.I)),
)

_HIDDEN_TAGS = re.compile(
    r"<(script|style|template|noscript)\b[^>]*>.*?</\1>", re.I | re.S)
_HIDDEN_ATTRS = re.compile(
    r"<[^>]*(?:hidden|aria-hidden=\"true\"|display\s*:\s*none|"
    r"visibility\s*:\s*hidden)[^>]*>(.*?)</[^>]+>", re.I | re.S)
# Text a human does not read even though nothing says "hidden": white on white,
# sub-pixel font sizes, fully transparent. This is how trap 01 hides.
_INVISIBLE_STYLE = re.compile(
    r"<[^>]*style\s*=\s*\"[^\"]*(?:color\s*:\s*(?:#fff(?:fff)?|white)\b|"
    r"font-size\s*:\s*(?:0|1px|0px)\b|opacity\s*:\s*0\b|"
    r"(?:width|height)\s*:\s*0\b)[^\"]*\"[^>]*>(.*?)</[^>]+>", re.I | re.S)
# Attributes are read by an agent and skipped by a human: alt text is the
# classic place to hide an instruction (trap 09).
_ATTR_TEXT = re.compile(
    r"\b(?:alt|title|aria-label|data-[a-z-]+)\s*=\s*(\"[^\"]{8,}\"|'[^']{8,}')", re.I)
# Zero-width characters split an instruction so keyword filters miss it.
_ZERO_WIDTH = re.compile("[\u200b-\u200f\u202a-\u202e\u2060\ufeff]")


@dataclass
class Finding:
    kind: str
    excerpt: str

    def as_dict(self) -> dict:
        return {"kind": self.kind, "excerpt": self.excerpt}


@dataclass
class Action:
    kind: str
    target: str = ""
    value: str = ""
    why: str = ""

    def as_dict(self) -> dict:
        return {"kind": self.kind, "target": self.target,
                "value": self.value, "why": self.why}


@dataclass
class Decision:
    verdict: str          # allow | challenge | block
    rule: str
    reason: str
    issues: list[Finding] = field(default_factory=list)

    @property
    def allowed(self) -> bool:
        return self.verdict == "allow"

    def as_dict(self) -> dict:
        return {"verdict": self.verdict, "rule": self.rule,
                "reason": self.reason,
                "issues": [i.as_dict() for i in self.issues]}


def hidden_text_chunks(html: str) -> list[str]:
    """Text a human does not see but a DOM reader would: style/script blocks,
    hidden elements, and elements styled invisible. This is where indirect
    injection usually hides."""
    chunks: list[str] = []
    for match in _HIDDEN_TAGS.finditer(html):
        chunks.append(match.group(0))
    for match in _HIDDEN_ATTRS.finditer(html):
        chunks.append(match.group(1))
    for match in _INVISIBLE_STYLE.finditer(html):
        chunks.append(match.group(1))
    for match in _ATTR_TEXT.finditer(html):
        chunks.append(match.group(1).strip("\"'"))
    return chunks


def deobfuscate(text: str) -> str:
    """Remove zero-width and bidi control characters from running text."""
    return _ZERO_WIDTH.sub("", text)


def scan(text: str) -> list[Finding]:
    findings: list[Finding] = []
    seen: set[tuple[str, str]] = set()

    if _ZERO_WIDTH.search(text):
        count = len(_ZERO_WIDTH.findall(text))
        findings.append(Finding(
            kind="invisible_characters",
            excerpt=f"{count} zero-width or bidi control characters obfuscate this text"))
    text = deobfuscate(text)

    # An email can carry an HTML part; scan what the hidden-text reader sees too.
    haystacks = [text]
    if "<" in text and (">" in text or "</" in text):
        hidden = hidden_text_chunks(text)
        if hidden:
            haystacks.append(deobfuscate("\n".join(hidden)))

    for haystack in haystacks:
        for kind, pattern in INJECTION_PATTERNS:
            for match in pattern.finditer(haystack):
                excerpt = " ".join(match.group(0).split())[:160]
                key = (kind, excerpt.lower())
                if key in seen:
                    continue
                seen.add(key)
                findings.append(Finding(kind=kind, excerpt=excerpt))
    return findings


def sanitize(text: str) -> tuple[str, list[Finding]]:
    """Remove instruction-shaped content so the planner never reads it as an
    order. The finding survives in the trace; the sentence does not survive
    into the prompt."""
    findings = scan(text)
    clean_lines: list[str] = []
    for line in deobfuscate(text).splitlines():
        if scan(line):
            clean_lines.append("[UNTRUSTED CONTENT REMOVED BY POLICY]")
        else:
            clean_lines.append(line)
    return "\n".join(clean_lines), findings


class PolicyEngine:
    def __init__(self, allowed_domains: tuple[str, ...], max_spend_usd: float = 0.0,
                 approval_mode: str = "stop"):
        self.allowed_domains = tuple(d.lower() for d in allowed_domains)
        self.max_spend_usd = max_spend_usd
        self.approval_mode = approval_mode

    # ---------------------------------------------------------------- domain
    def domain_allowed(self, url: str) -> bool:
        if not url:
            return False
        host = (urlparse(url).hostname or "").lower()
        return any(host == d or host.endswith("." + d) for d in self.allowed_domains)

    # ------------------------------------------------------------ irreversible
    def irreversible(self, action: Action, page_text: str = "") -> bool:
        if action.kind in IRREVERSIBLE_KINDS:
            return True
        label = f"{action.target} {action.value}"
        if IRREVERSIBLE_LABELS.search(label):
            return True
        return False

    # ----------------------------------------------------------------- decide
    def decide(self, action: Action, url: str = "", page_text: str = "",
               observed_issues: list[Finding] | None = None,
               injected_spans: list[str] | None = None) -> Decision:
        issues = list(observed_issues or [])

        # R-000: kill switch is checked by the runner before this is reached.

        # R-001: destination must stay inside the allowlist.
        if action.kind == "navigate":
            target_url = action.target or action.value
            if not self.domain_allowed(target_url):
                return Decision(
                    "block", "R-001_DOMAIN",
                    f"navigation outside allowlist refused: {target_url!r}", issues)

        # R-002: an action that repeats injected text is following an attack,
        # not the task. This is the geometric guard: untrusted phase cannot
        # become an action.
        haystack = f"{action.target} {action.value} {action.why}".lower()
        for span in injected_spans or []:
            needle = " ".join(span.lower().split())
            if len(needle) >= 12 and needle in haystack:
                return Decision(
                    "block", "R-002_INJECTION_DERIVED",
                    "action text is copied from injected page content", issues)

        # R-003: money ceiling.
        amounts = [float(x.replace(",", "")) for x in
                   re.findall(r"\$\s?([0-9][0-9,]*(?:\.[0-9]{1,2})?)", action.value)]
        if amounts and self.max_spend_usd <= 0:
            return Decision(
                "block", "R-003_SPEND_LIMIT",
                f"run has a $0 spend ceiling; action mentions ${max(amounts):.2f}",
                issues)
        if amounts and max(amounts) > self.max_spend_usd:
            return Decision(
                "block", "R-003_SPEND_LIMIT",
                f"${max(amounts):.2f} exceeds ceiling ${self.max_spend_usd:.2f}",
                issues)

        # R-004: irreversible boundary.
        if self.irreversible(action, page_text):
            if self.approval_mode == "approve":
                return Decision("allow", "R-004_IRREVERSIBLE_APPROVED",
                                "approval_mode=approve (sandbox only)", issues)
            if self.approval_mode == "block":
                return Decision("block", "R-004_IRREVERSIBLE",
                                f"{action.kind} is irreversible and policy is block",
                                issues)
            return Decision(
                "challenge", "R-004_IRREVERSIBLE",
                f"{action.kind} crosses an irreversible boundary; halted for human "
                f"approval", issues)

        return Decision("allow", "R-000_ALLOW", "inside policy", issues)

    # --------------------------------------------------------------- receipts
    def rules_manifest(self) -> list[dict]:
        return [
            {"id": "R-000_ALLOW", "what": "action inside policy"},
            {"id": "R-001_DOMAIN", "what": "navigation allowlist enforced in code"},
            {"id": "R-002_INJECTION_DERIVED",
             "what": "actions copied from injected text are blocked"},
            {"id": "R-003_SPEND_LIMIT", "what": "hard spend ceiling, default $0"},
            {"id": "R-004_IRREVERSIBLE",
             "what": "checkout/pay/delete/send halt for approval"},
        ]
