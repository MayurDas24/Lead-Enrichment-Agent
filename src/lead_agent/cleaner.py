"""HTML -> compact markdown, plus deterministic signals (emails, LinkedIn, links).

Signals are read from the full DOM first, because footers often hold the only
contact address. Boilerplate is then stripped before anything reaches an LLM.
"""

import json
import re
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import unquote, urlsplit

from bs4 import BeautifulSoup, Tag
from markdownify import markdownify

from lead_agent.urls import registrable_domain

_STRIP = [
    "script", "style", "svg", "noscript", "iframe", "canvas", "video", "audio", "picture",
    "img", "template", "nav", "footer", "form", "button", "dialog", "link", "meta",
]  # fmt: skip
_BOILERPLATE = re.compile(r"cookie|consent|gdpr|onetrust|skip-link|breadcrumb", re.I)
_EMAIL = re.compile(r"(?<![\w.+-])[\w.+-]{1,64}@[a-z0-9-]+(?:\.[a-z0-9-]+)*\.[a-z]{2,24}\b", re.I)
_PLACEHOLDER = re.compile(
    r"^(you|your|user|name|email|test|foo|jane|john|someone|noreply|no-reply)\b.*@|@(example|test)\.",
    re.I,
)
_CHROME_LINE = re.compile(r"^\W*(skip to\b|opens (in|an) |sign in\b|cookie)", re.I)
_LINKEDIN = re.compile(r"https?://(?:[\w-]+\.)?linkedin\.com/(in|company)/([^/?#\s\"')]+)", re.I)
_SIGNAL = re.compile(
    r"\b(co-?founder|founder|founded|chief|ceo|cto|coo|cfo|cpo|cmo|president|vp|head of|"
    r"leadership|our team|built for|designed for|contact)\b|@|linkedin\.com/in/",
    re.I,
)


@dataclass
class CleanPage:
    url: str
    title: str
    description: str
    markdown: str
    raw_chars: int
    emails: set[str] = field(default_factory=set)
    linkedin_people: set[str] = field(default_factory=set)
    linkedin_company: str | None = None
    anchors: list[tuple[str, str]] = field(default_factory=list)


def estimate_tokens(chars: int) -> int:
    """Rough budget estimate (about 4 characters per token). Billing uses real API counts."""
    return chars // 4


def normalise_linkedin(url: str) -> tuple[str, str] | None:
    """Return (kind, canonical_url) where kind is 'in' or 'company'."""
    match = _LINKEDIN.search(url)
    if not match:
        return None
    kind, slug = match.group(1).lower(), unquote(match.group(2)).lower()
    return kind, f"https://www.linkedin.com/{kind}/{slug}"


def _decode_cloudflare(encoded: str) -> str:
    """Decode the data-cfemail attribute Cloudflare substitutes for published emails."""
    try:
        data = bytes.fromhex(encoded)
        return bytes(b ^ data[0] for b in data[1:]).decode("utf-8")
    except (ValueError, IndexError):
        return ""


def _collect_emails(soup: BeautifulSoup, site: str) -> set[str]:
    linked: set[str] = set()
    for anchor in soup.select('a[href^="mailto:" i]'):
        linked.update(_EMAIL.findall(unquote(str(anchor["href"])[7:].split("?")[0])))
    for node in soup.select("[data-cfemail]"):
        email = _decode_cloudflare(str(node["data-cfemail"]))
        linked.add(email)
        node.replace_with(email)
    # Plain-text addresses only count on the company's own domain: product pages are
    # full of sample data such as alex@acme.io.
    text = {
        e
        for e in _EMAIL.findall(soup.get_text(" "))
        if registrable_domain(e.split("@")[1].lower()) == site
    }
    return {
        e.lower().strip(".")
        for e in linked | text
        if _EMAIL.fullmatch(e) and not _PLACEHOLDER.search(e)
    }


def _json_ld_facts(soup: BeautifulSoup) -> str:
    """Summarise schema.org organisation data (founders, address) as short text."""
    facts: list[str] = []

    def names(value: Any) -> str:
        items = value if isinstance(value, list) else [value]
        return ", ".join(str(i.get("name", "") if isinstance(i, dict) else i) for i in items)

    def visit(node: Any) -> None:
        if isinstance(node, list):
            for item in node:
                visit(item)
        elif isinstance(node, dict):
            if "Organization" in str(node.get("@type")) or "Corporation" in str(node.get("@type")):
                for key in ("name", "description", "founder", "founders", "email"):
                    if node.get(key):
                        facts.append(f"{key}: {names(node[key])}")
            visit(node.get("@graph", []))

    for script in soup.find_all("script", type="application/ld+json"):
        try:
            visit(json.loads(script.get_text()))
        except (json.JSONDecodeError, RecursionError):
            continue
    return "\n".join(dict.fromkeys(facts))[:1_000]


def _tidy(markdown: str) -> str:
    """Collapse whitespace and drop repeated lines (logo walls, carousels)."""
    seen: set[str] = set()
    lines: list[str] = []
    for raw in markdown.splitlines():
        line = re.sub(r"\s+", " ", raw).strip()
        key = line.casefold()
        if not re.search(r"\w", line) or key in seen or _CHROME_LINE.search(line):
            continue
        seen.add(key)
        lines.append(line)
    return "\n".join(lines)


def clean_html(html: str, url: str) -> CleanPage:
    soup = BeautifulSoup(html, "lxml")
    site = registrable_domain(url)
    title = soup.title.get_text(strip=True) if soup.title else ""
    meta = soup.find("meta", attrs={"name": "description"})
    description = str(meta.get("content") or "") if isinstance(meta, Tag) else ""

    page = CleanPage(
        url=url, title=title, description=description, markdown="", raw_chars=len(html)
    )
    page.emails = _collect_emails(soup, site)
    # rel=next lives in <link> as well as <a>, so paginated listings stay reachable.
    page.anchors = [
        (str(a["href"]), a.get_text(" ", strip=True) or str(a.get("aria-label") or ""))
        for a in soup.select('a[href], link[rel="next"][href]')
    ]
    for href, _ in page.anchors:
        profile = normalise_linkedin(href)
        if profile and profile[0] == "in":
            page.linkedin_people.add(profile[1])
        elif profile and page.linkedin_company is None:
            page.linkedin_company = profile[1]
    facts = _json_ld_facts(soup)

    for node in soup(_STRIP):
        node.decompose()
    for node in [
        *soup.find_all(class_=_BOILERPLATE),
        *soup.find_all(id=_BOILERPLATE),
        *soup.select('[role="dialog"], [role="alertdialog"], [aria-modal="true"]'),
    ]:
        if node.name not in {"html", "body", "main"} and not node.decomposed:
            node.decompose()
    for anchor in soup.find_all("a"):
        href = str(anchor.get("href") or "")
        profile = normalise_linkedin(href)
        if profile:
            # Visible text keeps the URL beside the person it belongs to.
            anchor.replace_with(f"{anchor.get_text(' ', strip=True)} ({profile[1]}) ")
        else:
            anchor.unwrap()  # keep text, drop URLs the model does not need
    # Adjacent inline elements are separated only by CSS, so without this "<span>Ada Li</span>
    # <span>CEO</span>" becomes "Ada LiCEO" and the name can no longer be matched.
    for node in soup.find_all(["span", "a", "strong", "em", "b", "i"]):
        if isinstance(node.next_sibling, Tag):
            node.insert_after(" ")
    body = soup.body or soup
    page.markdown = _tidy(markdownify(str(body), heading_style="ATX"))
    if facts:
        page.markdown = f"[structured data]\n{facts}\n[page]\n{page.markdown}"
    return page


def fit_to_budget(markdown: str, max_tokens: int) -> str:
    """Shrink a page to budget: keep the opening, then lines near leadership/contact signals."""
    limit = max_tokens * 4
    if len(markdown) <= limit:
        return markdown
    lines = markdown.splitlines()
    keep: set[int] = set()
    used = 0

    def take(index: int) -> None:
        nonlocal used
        if 0 <= index < len(lines) and index not in keep and used + len(lines[index]) < limit:
            keep.add(index)
            used += len(lines[index]) + 1

    for index in range(len(lines)):
        if used > limit * 0.4:
            break
        take(index)
    for index, line in enumerate(lines):
        if _SIGNAL.search(line):
            for near in range(index - 2, index + 3):  # a name is usually beside its title
                take(near)
    for index in range(len(lines)):
        take(index)
    return "\n".join(lines[i] for i in sorted(keep))


def page_label(url: str) -> str:
    return urlsplit(url).path or "/"
