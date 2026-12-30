"""URL normalisation, same-site checks and heuristic link ranking."""

import re
from dataclasses import dataclass
from urllib.parse import urldefrag, urljoin, urlsplit, urlunsplit

import tldextract

# The bundled public-suffix snapshot is used, so no network call happens here.
_extract = tldextract.TLDExtract(suffix_list_urls=())

_SKIP_EXTENSIONS = re.compile(
    r"\.(pdf|zip|png|jpe?g|gif|svg|webp|ico|mp4|mp3|css|js|json|xml|txt|md|dmg|exe|gz)$", re.I
)
_LOCALE = re.compile(r"^/(?:[a-z]{2}(?:-[a-z]{2})?|jp)(?=/)", re.I)
_LOW_VALUE_HOSTS = re.compile(r"^(docs|status|api|app|dashboard|learning|community|support)\.")

# (category, score, pattern). The first matching rule wins. Patterns are matched against
# whole path segments: "/contact-us" is a contact page, "/solutions/contact-center" is not.
_RULES: list[tuple[str, int, re.Pattern[str]]] = [
    ("noise", 0, re.compile(r"/(log-?in|sign-?(in|up)|tags?|search|docs?|changelog)(/|$)", re.I)),
    ("legal", 12, re.compile(r"/(privacy|terms|legal|security|dpa|imprint)([-/]|$)", re.I)),
    ("team", 100, re.compile(r"/(our-)?(team|leadership|people|founders|management)/?$", re.I)),
    ("contact", 80, re.compile(r"/(contact(-us|-sales|/sales)?|get-in-touch)/?$", re.I)),
    ("careers", 45, re.compile(r"/(careers?|jobs)/?$", re.I)),
    ("press", 50, re.compile(r"/(press|newsroom|media-kit)[\w-]*/?$", re.I)),
    ("about", 90, re.compile(r"/(about[\w-]*|company|who-we-are|our-story)/?$", re.I)),
    ("pricing", 40, re.compile(r"/pricing/?$", re.I)),
    ("customers", 25, re.compile(r"/(customers|enterprise|solutions|product)/?$", re.I)),
    ("blog", 20, re.compile(r"/(blog|news)/?$", re.I)),
]
_FUNDING = re.compile(r"series-[a-e]\b|funding|rais(es|ed|ing)|\bfounders?\b|introducing", re.I)

_EXECUTIVE = re.compile(
    r"\b(ceo|cto|cfo|coo|cmo|cro|cpo|s?vp|chief[- ]\w+[- ]officer)\b|/meet-(?!the\b)", re.I
)


@dataclass(frozen=True)
class Link:
    url: str
    text: str
    category: str
    score: int


def normalise_domain(value: str) -> str:
    """Return a bare hostname for 'https://WWW.Foo.com/x' style input, or raise ValueError."""
    value = value.strip()
    host = urlsplit(value if "://" in value else f"https://{value}").hostname or ""
    host = host.lower().rstrip(".").removeprefix("www.")
    if not _extract(host).top_domain_under_public_suffix:
        raise ValueError(f"not a valid public domain: {value!r}")
    return host


def registrable_domain(url_or_host: str) -> str:
    host = urlsplit(url_or_host).hostname if "://" in url_or_host else url_or_host
    return _extract(host or "").top_domain_under_public_suffix or (host or "")


def canonical(url: str) -> str:
    """Drop fragment, query, 'www.' and trailing slash so duplicates compare equal."""
    parts = urlsplit(urldefrag(url)[0])
    host = (parts.netloc or "").lower().removeprefix("www.")
    return urlunsplit(("https", host, parts.path.rstrip("/"), "", ""))


def classify(url: str, text: str = "") -> tuple[str, int]:
    """Score how likely a URL is to hold lead intelligence."""
    parts = urlsplit(url)
    path = parts.path or "/"
    if _SKIP_EXTENSIONS.search(path):
        return "noise", 0
    category, score = "other", 5
    for rule_category, rule_score, pattern in _RULES:
        if pattern.search(path):
            category, score = rule_category, rule_score
            break
    if category in {"blog", "other", "press"} and _FUNDING.search(f"{path} {text}"):
        category, score = "news", 35
    # "Meet our new CFO" posts are often the only place a company names its executives.
    if re.search(r"^/(blog|news|press)/", path) and _EXECUTIVE.search(f"{path} {text}"):
        category, score = "leadership_news", 60
    if score:
        # Official pages sit near the root; deep paths are often user-generated content.
        score -= 25 * max(0, path.strip("/").count("/") - 1)
        if _LOCALE.match(path):
            score -= 40
        if _LOW_VALUE_HOSTS.match(parts.hostname or ""):
            score -= 30
    return category, max(score, 0)


def rank_links(
    base_url: str, anchors: list[tuple[str, str]], site: str, seen: set[str]
) -> list[Link]:
    """Resolve, filter to the same site, de-duplicate and rank raw (href, text) pairs."""
    best: dict[str, Link] = {}
    for href, text in anchors:
        try:
            url = urldefrag(urljoin(base_url, href.strip()))[0]
            parts = urlsplit(url)
            same_site = parts.scheme in {"http", "https"} and registrable_domain(url) == site
        except ValueError:  # malformed href such as "http://[bad"
            continue
        key = canonical(url)
        if not same_site or key in seen:
            continue
        category, score = classify(url, text)
        if score > 0 and (key not in best or len(text) > len(best[key].text)):
            best[key] = Link(url, " ".join(text.split())[:80], category, score)
    return sorted(best.values(), key=lambda link: (-link.score, len(link.url), link.url))
