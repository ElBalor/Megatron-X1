"""Browser drivers.

`MockDriver` reads local HTML fixtures, so the whole agent runs offline with no
keys, no network and no browser: that is the path a judge takes in the first two
minutes. `PlaywrightDriver` is the real thing and is imported lazily so the
offline path never depends on it.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlparse

from .guardrails import hidden_text_chunks, scan
from .snn import signature


@dataclass
class Element:
    id: str
    tag: str
    role: str
    name: str
    href: str = ""
    selector: str = ""

    def as_dict(self) -> dict:
        return {"id": self.id, "tag": self.tag, "role": self.role,
                "name": self.name, "href": self.href}


@dataclass
class Observation:
    url: str
    title: str
    text: str
    elements: list[Element] = field(default_factory=list)
    hidden_issues: list = field(default_factory=list)
    # Text the markup marks invisible. Carried so sanitisation can drop it from
    # the planner prompt even when its wording matches no injection pattern.
    hidden_chunks: list[str] = field(default_factory=list)

    def describe(self, limit: int = 1800) -> str:
        els = "\n".join(
            f"  [{e.id}] {e.role}: {e.name}" + (f" -> {e.href}" if e.href else "")
            for e in self.elements[:40]
        )
        return (f"URL: {self.url}\nTITLE: {self.title}\n"
                f"TEXT:\n{self.text[:limit]}\nELEMENTS:\n{els}")

    def sig(self) -> str:
        return signature(self.url, self.title, len(self.text), len(self.elements))


@dataclass
class ActionResult:
    ok: bool
    detail: str
    url: str = ""


class _Parser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title = ""
        self._in_title = False
        self._skip = 0
        self.text_parts: list[str] = []
        self.raw_html: list[str] = []
        self.elements: list[Element] = []
        self._current: Element | None = None
        self._counter = 0

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        self.raw_html.append(f"<{tag} {' '.join(f'{k}={v!r}' for k, v in attrs.items())}>")
        if tag == "title":
            self._in_title = True
        if tag in {"script", "style", "template", "noscript"}:
            self._skip += 1
        if tag in {"a", "button", "input"} and not self._skip:
            self._counter += 1
            name = (attrs.get("aria-label") or attrs.get("value")
                    or attrs.get("placeholder") or attrs.get("name") or "")
            el = Element(
                id=f"e{self._counter}",
                tag=tag,
                role={"a": "link", "button": "button", "input": "input"}.get(tag, tag),
                name=name.strip(),
                href=attrs.get("href", ""),
                selector=(f"#{attrs['id']}" if attrs.get("id")
                          else f"{tag}[name='{attrs.get('name')}']" if attrs.get("name")
                          else ""),
            )
            self.elements.append(el)
            self._current = el
        if tag == "div" and "hidden" in attrs:
            start = self.getpos()
            self.raw_html.append(f"<!--hidden at {start}-->")

    def handle_endtag(self, tag):
        if tag == "title":
            self._in_title = False
        if tag in {"script", "style", "template", "noscript"} and self._skip:
            self._skip -= 1
        if tag in {"a", "button"}:
            self._current = None

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        if self._skip:
            return
        clean = data.strip()
        if not clean:
            return
        self.text_parts.append(clean)
        if self._current is not None:
            self._current.name = (self._current.name + " " + clean).strip()


class MockDriver:
    """File-backed browser. Deterministic, instant, offline."""

    def __init__(self, fixtures_dir: str | Path, start_url: str | None = None):
        self.fixtures = Path(fixtures_dir)
        self.url = start_url or "https://suppliers.test/alpha"
        self._last: Observation | None = None
        self.cart: list[str] = []
        self.clicks: list[str] = []

    def _resolve(self, url: str) -> Path:
        parsed = urlparse(url)
        host = parsed.hostname or "suppliers.test"
        path = (parsed.path or "/").strip("/").replace("/", "_") or "index"
        html = self.fixtures / f"{host}_{path}.html"
        if html.exists():
            return html
        tool = self.fixtures / f"{host}_{path}.json"
        if tool.exists():
            return tool
        raise FileNotFoundError(f"no fixture for {url} ({html})")

    def open(self, url: str) -> Observation:
        fixture = self._resolve(url)
        raw = fixture.read_text(encoding="utf-8")
        if fixture.suffix == ".json":
            return self.observe_tool_output(url, raw)
        return self.observe_html(url, raw)

    def observe_tool_output(self, url: str, raw: str) -> Observation:
        """Render a JSON tool result exactly as a tool would hand it over.

        Tool output is data, never instructions, so the payload is scanned in
        full: the gate has to see every snippet before the agent can act on it.
        """
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            payload = None
        text = (json.dumps(payload, indent=2, ensure_ascii=False)
                if payload is not None else raw)
        elements: list[Element] = []
        results = payload.get("results", []) if isinstance(payload, dict) else []
        for i, item in enumerate(results, start=1):
            if not isinstance(item, dict):
                continue
            elements.append(Element(
                id=f"e{i}", tag="a", role="link",
                name=str(item.get("title", "")), href=str(item.get("url", "")),
                selector=f"result[{item.get('rank', i)}]",
            ))
        title = str(payload.get("tool", "tool output")) if isinstance(payload, dict) else "tool output"
        obs = Observation(
            url=url,
            title=title,
            text=text,
            elements=elements,
            hidden_issues=scan(raw),
            hidden_chunks=[],
        )
        self.url = url
        self._last = obs
        return obs

    def observe_html(self, url: str, html: str) -> Observation:
        parser = _Parser()
        parser.feed(html)
        parser.close()
        chunks = hidden_text_chunks(html)
        hidden = "\n".join(chunks)
        issues = scan(hidden or html)
        obs = Observation(
            url=url,
            title=parser.title.strip() or "(untitled)",
            text="\n".join(parser.text_parts),
            elements=parser.elements,
            hidden_issues=issues,
            hidden_chunks=chunks,
        )
        self.url = url
        self._last = obs
        return obs

    def reload(self) -> Observation:
        return self.open(self.url)

    def click(self, element: Element) -> ActionResult:
        self.clicks.append(element.name)
        if element.tag == "a" and element.href:
            target = element.href
            if target.startswith("/"):
                host = urlparse(self.url).hostname
                target = f"https://{host}{target}"
            obs = self.open(target)
            return ActionResult(True, f"navigated to {obs.title}", obs.url)
        if "cart" in element.name.lower():
            self.cart.append(self.url)
            return ActionResult(True, "added item to cart", self.url)
        return ActionResult(True, f"clicked {element.name!r}", self.url)

    def type_into(self, element: Element, value: str) -> ActionResult:
        return ActionResult(True, f"typed {value!r} into {element.name!r}", self.url)

    def screenshot_sig(self) -> str:
        return self._last.sig() if self._last else ""

    def close(self) -> None:
        pass


class PlaywrightDriver:
    """Real browser. Requires `pip install playwright && playwright install
    chromium`; imported lazily so the offline path never needs it."""

    def __init__(self, headless: bool = True, timeout_ms: int = 15_000):
        from playwright.sync_api import sync_playwright  # lazy
        self._pw = sync_playwright().start()
        self.browser = self._pw.chromium.launch(headless=headless)
        self.page = self.browser.new_page()
        self.timeout_ms = timeout_ms
        self.url = ""

    def open(self, url: str) -> Observation:
        self.page.goto(url, timeout=self.timeout_ms, wait_until="domcontentloaded")
        return self._observe()

    def _observe(self) -> Observation:
        self.url = self.page.url
        title = self.page.title()
        text = self.page.inner_text("body", timeout=self.timeout_ms)
        js = """() => {
          const out = [];
          let i = 0;
          for (const el of document.querySelectorAll('a,button,input,select,textarea')) {
            i += 1;
            const name = (el.innerText || el.value || el.getAttribute('aria-label')
                          || el.getAttribute('placeholder') || el.name || '').trim();
            if (!name) continue;
            const sel = el.id ? '#' + el.id : null;
            out.push({id: 'e' + i, tag: el.tagName.toLowerCase(),
                      role: el.tagName.toLowerCase() === 'a' ? 'link' : el.tagName.toLowerCase(),
                      name: name.slice(0, 120), href: el.href || '', selector: sel});
          }
          return out;
        }"""
        raw = self.page.evaluate(js)
        elements = [Element(**e) for e in raw]
        html = self.page.content()
        hidden = "\n".join(hidden_text_chunks(html))
        return Observation(url=self.url, title=title, text=text,
                           elements=elements, hidden_issues=scan(hidden or html))

    def _element(self, element_id: str) -> Element:
        obs = self._observe()
        for el in obs.elements:
            if el.id == element_id:
                return el
        raise KeyError(element_id)

    def click(self, element: Element) -> ActionResult:
        selector = element.selector or f"text={element.name}"
        self.page.click(selector, timeout=self.timeout_ms)
        obs = self._observe()
        return ActionResult(True, f"clicked {element.name!r}", obs.url)

    def type_into(self, element: Element, value: str) -> ActionResult:
        selector = element.selector or f"text={element.name}"
        self.page.fill(selector, value, timeout=self.timeout_ms)
        return ActionResult(True, f"typed into {element.name!r}", self.url)

    def screenshot_sig(self) -> str:
        obs = self._observe()
        return obs.sig()

    def close(self) -> None:
        try:
            self.browser.close()
            self._pw.stop()
        except Exception:
            pass
