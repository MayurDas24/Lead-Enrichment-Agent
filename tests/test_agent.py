"""Agent behaviour with scripted pages and a scripted model: routing, grounding, isolation."""

from collections.abc import Callable

import pytest
from pydantic import BaseModel

from lead_agent.agent import LeadAgent
from lead_agent.browser import FetchResult
from lead_agent.cleaner import CleanPage, clean_html
from lead_agent.config import Settings
from lead_agent.grounding import ground_people
from lead_agent.llm.base import LLMClient, LLMError, RawCompletion
from lead_agent.output import write_records
from lead_agent.schemas import ExtractionDraft, FetchStatus, LinkPlan, PersonDraft, RunStatus
from lead_agent.search import SearchHit, pick_profile

PAD = "<p>Acme makes developer tools for backend teams everywhere.</p>"
HOME = f'<body><h1>Acme</h1>{PAD}<a href="/company">Company</a><a href="/blog">Blog</a></body>'
COMPANY = f"""<body>{PAD}<p>Ada Li, CEO <a href="https://linkedin.com/in/ada-li">in</a></p>
<h2>Investors</h2><p>Bob Ray, Founder of OtherCo</p>
<a href="mailto:sales@acme.com">Sales</a></body>"""


class FakeFetcher:
    def __init__(self, pages: dict[str, str | FetchStatus | Exception], robots: str = "") -> None:
        self.pages, self.robots, self.fetched = pages, robots, list[str]()

    async def fetch(self, url: str) -> FetchResult:
        self.fetched.append(url)
        page = self.pages.get(url, FetchStatus.NOT_FOUND)
        if isinstance(page, Exception):
            raise page
        if isinstance(page, FetchStatus):
            return FetchResult(url, url, page, error=str(page))
        return FetchResult(url, url, FetchStatus.OK, 200, page)

    async def get_text(self, url: str) -> str:
        return self.robots if url.endswith("robots.txt") else ""


class FakeLLM(LLMClient):
    provider = "fake"

    def __init__(self, extract: Callable[[str], ExtractionDraft]) -> None:
        super().__init__("fake", (1.0, 1.0))
        self.extract, self.prompts = extract, list[str]()

    async def _complete(self, system: str, user: str, schema: type[BaseModel]) -> RawCompletion:
        self.prompts.append(user)
        reply = (
            LinkPlan(reasoning="", link_ids=[99, 0]) if schema is LinkPlan else self.extract(user)
        )
        return RawCompletion(reply.model_dump_json(), 1_000, 100)


def person(
    name: str, relationship: str, linkedin: str | None = None, employer: str | None = None
) -> PersonDraft:
    return PersonDraft(
        name=name, title="CEO", relationship=relationship, linkedin_url=linkedin, employer=employer
    )


def draft(*people: PersonDraft, emails: tuple[str, ...] = ()) -> ExtractionDraft:
    return ExtractionDraft(
        company_name="Acme", overview_what="Acme makes tools", overview_how="It is fast.",
        target_audience="Backend developers", contact_emails=list(emails), people=list(people),
        confidence=7.0,
    )  # fmt: skip


def settings(**kwargs: object) -> Settings:
    return Settings(_env_file=None, **kwargs)


async def test_happy_path_is_grounded() -> None:
    llm = FakeLLM(
        lambda _: draft(
            person("Ada Li", "leadership", "https://www.linkedin.com/in/ada-li/"),
            person("Bob Ray", "investor_or_advisor"),
            person("Made Up", "leadership"),
            emails=("sales@acme.com", "ceo@acme.com"),
        )
    )
    fetcher = FakeFetcher({"https://acme.com/": HOME, "https://acme.com/company": COMPANY})
    record = await LeadAgent(settings(), fetcher, llm).run_domain("acme.com")

    assert record.status is RunStatus.SUCCESS
    assert record.company_overview == "Acme makes tools. It is fast."
    assert [p.name for p in record.leadership] == ["Ada Li"]
    assert record.leadership[0].linkedin_source == "website"
    assert record.leadership[0].source_url == "https://acme.com/company"
    assert [(c.email, c.category) for c in record.contact_points] == [("sales@acme.com", "sales")]
    assert any("Made Up" in issue for issue in record.issues)
    assert any("ceo@acme.com" in issue for issue in record.issues)
    assert 0 < record.confidence_score <= 1  # out-of-range self-score was clamped
    assert record.usage.estimated_cost_usd and record.usage.context_reduction_pct


async def test_agent_plans_again_only_while_data_is_missing() -> None:
    pages = {f"https://acme.com/{p}": f"<body>{PAD}{p}</body>" for p in ("company", "blog")}
    fetcher = FakeFetcher({"https://acme.com/": HOME, **pages})
    config = settings(pages_per_round=1, max_rounds=3)
    record = await LeadAgent(config, fetcher, FakeLLM(lambda _: draft())).run_domain("acme.com")
    assert fetcher.fetched == [f"https://acme.com/{p}" for p in ("", "company", "blog")]
    assert record.status is RunStatus.SUCCESS
    assert record.leadership == []

    fetcher = FakeFetcher({"https://acme.com/": HOME, "https://acme.com/company": COMPANY})
    llm = FakeLLM(lambda _: draft(person("Ada Li", "leadership")))
    await LeadAgent(config, fetcher, llm).run_domain("acme.com")
    assert "https://acme.com/blog" not in fetcher.fetched


async def test_llm_outage_still_returns_deterministic_data() -> None:
    def broken(_: str) -> ExtractionDraft:
        raise LLMError("groq HTTP 503")

    fetcher = FakeFetcher({"https://acme.com/": HOME, "https://acme.com/company": COMPANY})
    record = await LeadAgent(settings(), fetcher, FakeLLM(broken)).run_domain("acme.com")
    assert record.status is RunStatus.PARTIAL
    assert record.contact_points[0].email == "sales@acme.com"
    assert any("503" in issue for issue in record.issues)


@pytest.mark.parametrize(
    ("domain", "home", "robots"),
    [
        ("acme.com", FetchStatus.BLOCKED, ""),
        ("acme.com", FetchStatus.TIMEOUT, ""),
        ("acme.com", RuntimeError("browser exploded"), ""),
        ("acme.com", HOME, "User-agent: *\nDisallow: /"),
        ("not a domain", HOME, ""),
    ],
)
async def test_bad_sites_return_failed_records(domain: str, home: object, robots: str) -> None:
    fetcher = FakeFetcher({"https://acme.com/": home}, robots)  # type: ignore[dict-item]
    record = await LeadAgent(settings(), fetcher, None).run_domain(domain)
    assert record.status is RunStatus.FAILED
    assert record.confidence_score == 0
    assert record.issues


async def test_domain_deadline_keeps_partial_work() -> None:
    import asyncio

    class Slow(FakeFetcher):
        async def fetch(self, url: str) -> FetchResult:
            if url.endswith("company"):
                await asyncio.sleep(30)
            return await super().fetch(url)

    fetcher = Slow({"https://acme.com/": HOME})
    record = await LeadAgent(settings(domain_timeout_s=0.5), fetcher, None).run_domain("acme.com")
    assert record.status is RunStatus.PARTIAL
    assert any("domain limit" in issue for issue in record.issues)


def people_page(url: str, body: str) -> CleanPage:
    return clean_html(f"<body>{body}</body>", url)


def test_customer_in_testimonial_is_not_leadership() -> None:
    """Regression: a Good Tape co-founder quoted on supabase.com was listed as Supabase staff."""
    page = people_page("https://acme.com/sales", "<p>Jo Doe, Co-founder, Good Tape</p>")
    claimed = person("Jo Doe", "leadership", employer="Good Tape")
    leaders, issues = ground_people([claimed], [page], ["acme", "Acme"])
    assert leaders == []
    assert "Good Tape" in issues[0]
    own = person("Jo Doe", "leadership", employer="Acme, Inc.")
    assert ground_people([own], [page], ["acme", "Acme"])[0]


def test_first_name_is_expanded_or_dropped() -> None:
    """Regression: a post signed 'Jordan' has the full name only in its byline."""
    signed = people_page("https://acme.com/blog/a", "<p>Jordan Dearsley</p><p>- Jordan</p>")
    claimed = [person("Jordan", "leadership")]
    assert ground_people(claimed, [signed], ["Acme"])[0][0].name == "Jordan Dearsley"
    unknown = people_page("https://acme.com/blog/b", "<p>- Jordan</p>")
    assert ground_people(claimed, [unknown], ["Acme"])[0] == []


def test_source_prefers_page_with_title_even_when_spans_are_adjacent() -> None:
    podcast = people_page("https://acme.com/company", "<p>Podcast with Ada Li</p>")
    byline = people_page("https://acme.com/blog", "<div><span>Ada Li</span><span>CEO</span></div>")
    leaders, _ = ground_people([person("Ada Li", "leadership")], [podcast, byline], ["Acme"])
    assert leaders[0].source_url == "https://acme.com/blog"


async def test_a_bare_byline_does_not_end_the_search() -> None:
    """Regression: a post author without a title stopped the hunt for vapi.ai's executives."""
    pages = {
        "https://acme.com/": HOME,
        "https://acme.com/company": f"<body>{PAD}<p>Jo Doe</p></body>",
    }
    byline = PersonDraft(
        name="Jo Doe", employer=None, title=None, relationship="team_member", linkedin_url=None
    )
    fetcher = FakeFetcher(pages)
    config = settings(pages_per_round=1, max_rounds=2)
    await LeadAgent(config, fetcher, FakeLLM(lambda _: draft(byline))).run_domain("acme.com")
    assert "https://acme.com/blog" in fetcher.fetched


def test_site_profile_is_used_when_the_model_overlooks_it() -> None:
    page = people_page(
        "https://acme.com/team", '<p>Ada Li, CEO</p><a href="https://linkedin.com/in/adali">x</a>'
    )
    [leader], _ = ground_people([person("Ada Li", "leadership")], [page], ["Acme"])
    assert (leader.linkedin_url, leader.linkedin_source) == (
        "https://www.linkedin.com/in/adali",
        "website",
    )


def test_source_prefers_the_page_about_the_person() -> None:
    teaser = people_page("https://acme.com/blog/other", "<p>Read more: Ada Li, CEO</p>")
    about = people_page("https://acme.com/blog/ada", "<p>Ada Li, CEO</p><p>We asked Ada Li why</p>")
    [leader], _ = ground_people([person("Ada Li", "leadership")], [teaser, about], ["Acme"])
    assert leader.source_url == "https://acme.com/blog/ada"


def test_profile_must_match_person_and_company() -> None:
    url = "https://in.linkedin.com/in/ada"
    assert pick_profile([SearchHit(url, "Ada Li - Acme", "")], "Ada Li", "Acme")
    assert not pick_profile([SearchHit(url, "Ada Li - Baker", "Bakery")], "Ada Li", "Acme")
    assert not pick_profile([SearchHit(url, "Ada Smith - Acme", "Ada Li")], "Ada Li", "Acme")
    # Tavily may use the URL as the title, and LinkedIn may shorten the display name.
    bare = "https://www.linkedin.com/in/ada-li-46179937"
    assert pick_profile(
        [SearchHit(bare, bare, "# Ada Li Headline: CEO @ acme.com")], "Ada Li", "Acme"
    )
    assert pick_profile([SearchHit(bare, bare, "# Ada L Founder at Acme")], "Ada Li", "Acme")
    assert not pick_profile([SearchHit(bare, bare, "# Ada Li, baker")], "Ada Li", "Acme")
    other = "https://www.linkedin.com/in/adaline-smith"
    assert not pick_profile([SearchHit(other, other, "# Ada S at Acme")], "Ada Li", "Acme")
    company = "https://linkedin.com/company/acme"
    assert not pick_profile([SearchHit(company, "Ada Li Acme", "")], "Ada Li", "Acme")


async def test_csv_neutralises_formulas(tmp_path) -> None:  # type: ignore[no-untyped-def]
    fetcher = FakeFetcher({"https://acme.com/": HOME})
    record = await LeadAgent(settings(max_rounds=1), fetcher, None).run_domain("acme.com")
    record.company_name = '=HYPERLINK("http://evil")'
    write_records([record], tmp_path / "out.csv")
    assert "'=HYPERLINK" in (tmp_path / "out.csv").read_text("utf-8")
