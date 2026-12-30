"""Pure-function tests: URLs, robots.txt, cleaning and token budgeting."""

import pytest

from lead_agent.cleaner import clean_html, fit_to_budget
from lead_agent.robots import RobotsRules
from lead_agent.urls import classify, normalise_domain, rank_links


@pytest.mark.parametrize(
    "raw", ["postman.com", "https://WWW.Postman.com/pricing", " postman.com. "]
)
def test_normalise_domain(raw: str) -> None:
    assert normalise_domain(raw) == "postman.com"


@pytest.mark.parametrize("raw", ["", "localhost", "127.0.0.1", "not a domain", "http://[bad"])
def test_normalise_domain_rejects_junk(raw: str) -> None:
    with pytest.raises(ValueError):
        normalise_domain(raw)


@pytest.mark.parametrize(
    ("path", "category"),
    [
        ("/company/about-postman/", "about"),
        ("/company", "about"),
        ("/company/careers", "careers"),
        ("/contact/sales", "contact"),
        ("/solutions/contact-center", "other"),
        ("/someone/team-workspace/request/1", "other"),
        ("/terms-of-service", "legal"),
        ("/blog/series-b", "news"),
        ("/customers/cofounder", "other"),
        ("/blog/jane-doe-cfo", "leadership_news"),
        ("/blog/meet-jane-doe", "leadership_news"),
        ("/blog/meet-the-winners", "other"),
    ],
)
def test_classify(path: str, category: str) -> None:
    assert classify(f"https://x.com{path}")[0] == category


def test_rank_links_filters_and_orders() -> None:
    anchors = [
        ("/pricing", "Pricing"),
        ("/about#team", "About"),
        ("https://www.acme.com/about/", "About us again"),
        ("https://other.com/about", "Elsewhere"),
        ("mailto:a@acme.com", "Mail"),
        ("http://[broken", "Broken"),
        ("/brochure.pdf", "PDF"),
        ("/contact", "Contact"),
    ]
    links = rank_links("https://acme.com/", anchors, "acme.com", {"https://acme.com/contact"})
    assert [link.category for link in links] == ["about", "pricing"]


def test_robots_wildcards_and_longest_match() -> None:
    rules = RobotsRules(
        "User-agent: BadBot\nDisallow: /\n\nUser-agent: *\n"
        "Disallow: /private # note\nAllow: /private/ok\nDisallow: /*?ctx=\nDisallow: /*.pdf$"
    )
    assert rules.allows("https://x.com/about")
    assert not rules.allows("https://x.com/private/x")
    assert rules.allows("https://x.com/private/ok")
    assert not rules.allows("https://x.com/a?ctx=1")
    assert not rules.allows("https://x.com/a.pdf")
    assert RobotsRules("").allows("https://x.com/")


HTML = """<html><head><title>Acme</title><meta name="description" content="Acme tools">
<style>.x{color:red}</style><script>var secret = "tracking"</script></head><body>
<nav><a href="/about">About</a></nav>
<div class="cookie-banner">We use cookies</div>
<main><h1>Acme</h1><p>Write to hello@acme.com or alex@sample.io</p>
<svg><text>vector junk</text></svg>
<div>Ada Li, CEO <a href="https://uk.linkedin.com/in/ada-li/?trk=x">LinkedIn</a></div>
<p>Repeated</p><p>Repeated</p></main>
<footer><a href="mailto:sales@acme.com?subject=Hi">Sales</a>
<span data-cfemail="422a27232e362a022321 2f276c212d2f">[protected]</span>
<a href="https://linkedin.com/company/acme">in</a></footer></body></html>"""


def test_clean_html_strips_noise_but_keeps_signals() -> None:
    page = clean_html(HTML, "https://acme.com/")
    for junk in ("tracking", "color:red", "vector junk", "cookies", "About"):
        assert junk not in page.markdown
    assert page.markdown.count("Repeated") == 1
    assert "Ada Li, CEO LinkedIn (https://www.linkedin.com/in/ada-li)" in page.markdown
    # Footer mailto is kept, third-party sample address is not.
    assert {"hello@acme.com", "sales@acme.com"} <= page.emails
    assert "alex@sample.io" not in page.emails
    assert page.linkedin_people == {"https://www.linkedin.com/in/ada-li"}
    assert page.linkedin_company == "https://www.linkedin.com/company/acme"
    assert ("/about", "About") in page.anchors


def test_cloudflare_protected_email_is_decoded() -> None:
    key = 0x42
    encoded = bytes([key, *(b ^ key for b in b"health@acme.com")]).hex()
    page = clean_html(f'<body><a data-cfemail="{encoded}">x</a></body>', "https://acme.com")
    assert page.emails == {"health@acme.com"}


def test_fit_to_budget_keeps_opening_and_leadership() -> None:
    filler = [f"filler line number {i} with some words" for i in range(500)]
    filler[400] = "Ada Li\nCo-founder and CEO"
    text = fit_to_budget("\n".join(["# Acme", *filler]), 500)
    assert len(text) <= 2_000
    assert text.startswith("# Acme")
    assert "Ada Li\nCo-founder and CEO" in text
