"""LangGraph agent: open homepage -> (plan -> crawl -> extract)* -> enrich.

After each extraction the agent checks what is still missing and either plans another
round of navigation or stops. Each node handles its own expected failures; `run_domain`
is the last line of defence, so one bad site can never stop the batch.
"""

import asyncio
import logging
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from lead_agent.browser import Fetcher, FetchResult
from lead_agent.cleaner import CleanPage, clean_html, estimate_tokens, fit_to_budget
from lead_agent.config import Settings
from lead_agent.grounding import ground_contacts, ground_people, score, ungrounded_emails
from lead_agent.llm import LLMClient, LLMError, UsageTracker
from lead_agent.prompts import EXTRACT_SYSTEM, PLAN_SYSTEM, extraction_prompt, planning_prompt
from lead_agent.robots import RobotsRules
from lead_agent.schemas import (
    ExtractionDraft,
    FetchStatus,
    Leader,
    LeadRecord,
    LinkPlan,
    PageReport,
    RunStatus,
    Usage,
)
from lead_agent.search import LinkedInFinder, SearchError
from lead_agent.urls import (
    Link,
    canonical,
    classify,
    normalise_domain,
    rank_links,
    registrable_domain,
)

log = logging.getLogger(__name__)

MAX_LINKS_SHOWN = 25
MAX_PROFILE_SEARCHES = 5
MAX_SITEMAP_FILES = 4


@dataclass
class Research:
    """Everything learned about one domain so far."""

    domain: str
    home_url: str = ""
    site: str = ""
    robots: RobotsRules = field(default_factory=RobotsRules)
    pages: list[CleanPage] = field(default_factory=list)
    reports: list[PageReport] = field(default_factory=list)
    anchors: list[tuple[str, str]] = field(default_factory=list)
    seen: set[str] = field(default_factory=set)
    queue: list[str] = field(default_factory=list)
    extracted: int = 0  # number of pages already sent to the LLM
    drafts: list[ExtractionDraft] = field(default_factory=list)
    linkedin: dict[str, str] = field(default_factory=dict)
    rounds: int = 0
    sent_chars: int = 0
    llm_failed: bool = False
    issues: list[str] = field(default_factory=list)
    usage: UsageTracker = field(default_factory=UsageTracker)

    def note(self, issue: str) -> None:
        log.warning("[%s] %s", self.domain, issue)
        if issue not in self.issues:
            self.issues.append(issue)

    def leaders(self) -> tuple[list[Leader], list[str]]:
        people = [person for draft in self.drafts for person in draft.people]
        names = [self.site.split(".")[0], *(draft.company_name for draft in self.drafts[:1])]
        return ground_people(people, self.pages, names)

    def missing(self) -> list[str]:
        gaps = []
        if not self.drafts:
            gaps.append("company overview and target audience")
        # A bare name (such as a blog byline) is not enough to stop looking.
        if not any(leader.title for leader in self.leaders()[0]):
            gaps.append("leadership and founders with their titles")
        if not ground_contacts(self.pages):
            gaps.append("contact emails")
        return gaps


class State(TypedDict):
    research: Research


class LeadAgent:
    def __init__(
        self,
        settings: Settings,
        fetcher: Fetcher,
        llm: LLMClient | None,
        finder: LinkedInFinder | None = None,
    ) -> None:
        self._settings = settings
        self._fetcher = fetcher
        self._llm = llm
        self._finder = finder
        self._graph = self._build_graph()

    def _build_graph(self) -> Any:
        graph = StateGraph(State)
        graph.add_node("open_homepage", self._open_homepage)
        graph.add_node("plan", self._plan)
        graph.add_node("crawl", self._crawl)
        graph.add_node("extract", self._extract)
        graph.add_node("enrich", self._enrich)
        graph.add_edge(START, "open_homepage")
        graph.add_conditional_edges("open_homepage", self._after_homepage, ["plan", END])
        graph.add_edge("plan", "crawl")
        graph.add_edge("crawl", "extract")
        graph.add_conditional_edges("extract", self._after_extract, ["plan", "enrich"])
        graph.add_edge("enrich", END)
        return graph.compile()

    # ------------------------------ public API ------------------------------ #

    async def run_domain(self, raw_domain: str) -> LeadRecord:
        """Research one domain. Always returns a record; never raises for a bad site."""
        started = time.monotonic()
        research = Research(domain=raw_domain.strip())
        try:
            research.domain = normalise_domain(raw_domain)
            async with asyncio.timeout(self._settings.domain_timeout_s):
                await self._graph.ainvoke({"research": research})
        except ValueError as exc:
            research.note(str(exc))
        except TimeoutError:
            # `research` is mutated in place, so work done before the deadline is kept.
            research.note(f"stopped at the {self._settings.domain_timeout_s:.0f}s domain limit")
        except Exception as exc:  # deliberate catch-all: isolate failures per domain
            log.exception("[%s] unexpected failure", research.domain)
            research.note(f"unexpected {type(exc).__name__}: {exc}")
        return self._finalise(research, time.monotonic() - started)

    # -------------------------------- nodes --------------------------------- #

    async def _open_homepage(self, state: State) -> State:
        r = state["research"]
        r.site = registrable_domain(r.domain)
        r.robots = RobotsRules(await self._fetcher.get_text(f"https://{r.domain}/robots.txt"))
        for url in (f"https://{r.domain}/", f"https://www.{r.domain}/"):
            if not r.robots.allows(url):
                r.reports.append(PageReport(url=url, status=FetchStatus.ROBOTS_DISALLOWED))
                r.note("homepage disallowed by robots.txt")
                return state
            result = await self._fetcher.fetch(url)
            self._record(r, result)
            if result.ok:
                r.home_url = result.final_url
                if registrable_domain(result.final_url) != r.site:
                    r.site = registrable_domain(result.final_url)
                    r.note(f"domain redirects to {r.site}")
                r.anchors += await self._sitemap_links(r)
                break
            if result.status not in {FetchStatus.NETWORK_ERROR, FetchStatus.TIMEOUT}:
                break  # the server answered, so the www variant will not help
        return state

    async def _plan(self, state: State) -> State:
        r = state["research"]
        r.rounds += 1
        room = self._settings.max_pages - len(r.pages)
        limit = max(min(self._settings.pages_per_round, room), 0)
        allowed = [
            link
            for link in rank_links(r.home_url, r.anchors, r.site, r.seen)
            if r.robots.allows(link.url)
        ]
        links = [link for link in allowed if link.category != "legal"][:MAX_LINKS_SHOWN]
        r.queue = [link.url for link in links[:limit]]  # heuristic plan, used as fallback
        if self._llm and len(links) > limit > 0:
            try:
                plan = await self._llm.structured(
                    PLAN_SYSTEM,
                    planning_prompt(r.domain, r.missing(), links, limit),
                    LinkPlan,
                    r.usage,
                )
                chosen = _resolve(plan, links, limit)
                if chosen:
                    r.queue = chosen
                    log.info("[%s] plan: %s", r.domain, plan.reasoning)
            except LLMError as exc:
                r.note(f"link planning fell back to heuristics: {exc}")
        if r.rounds > 1 and not ground_contacts(r.pages):
            # Privacy and terms pages often print the only address on the site. They are
            # scanned for emails but never sent to the LLM.
            legal = [link.url for link in allowed if link.category == "legal"][:2]
            r.queue = r.queue[: max(limit - len(legal), 0)] + legal[:limit]
        return state

    async def _crawl(self, state: State) -> State:
        r = state["research"]
        r.seen.update(canonical(url) for url in r.queue)
        for result in await asyncio.gather(*(self._fetcher.fetch(url) for url in r.queue)):
            self._record(r, result)
        r.queue = []
        return state

    async def _extract(self, state: State) -> State:
        r = state["research"]
        fresh = [p for p in r.pages[r.extracted :] if classify(p.url)[0] != "legal"]
        if not self._llm or not fresh:
            return state
        pages = _pack(fresh, self._settings.context_budget)
        r.sent_chars += sum(len(text) for _, text in pages)
        try:
            draft = await self._llm.structured(
                EXTRACT_SYSTEM, extraction_prompt(r.domain, pages), ExtractionDraft, r.usage
            )
            r.drafts.append(draft)
            r.extracted = len(r.pages)
        except LLMError as exc:
            r.llm_failed = True
            r.note(f"LLM extraction failed: {exc}")
        return state

    async def _enrich(self, state: State) -> State:
        r = state["research"]
        if not self._finder or not r.drafts:
            return state
        leaders, _ = r.leaders()
        for leader in [p for p in leaders if not p.linkedin_url][:MAX_PROFILE_SEARCHES]:
            try:
                url = await self._finder.find(leader.name, r.drafts[0].company_name)
            except SearchError as exc:
                r.note(f"LinkedIn search stopped: {exc}")
                break
            if url:
                r.linkedin[leader.name] = url
        return state

    # -------------------------------- edges --------------------------------- #

    def _after_homepage(self, state: State) -> str:
        return "plan" if state["research"].pages else END

    def _after_extract(self, state: State) -> str:
        r = state["research"]
        done = (
            r.llm_failed
            or r.rounds >= self._settings.max_rounds
            or len(r.pages) >= self._settings.max_pages
            or not r.missing()
            or not rank_links(r.home_url, r.anchors, r.site, r.seen)
        )
        return "enrich" if done else "plan"

    # ------------------------------- helpers -------------------------------- #

    def _record(self, r: Research, result: FetchResult) -> None:
        """Log a fetch outcome and, if usable, clean the page into the research state."""
        r.seen.add(canonical(result.url))
        r.reports.append(
            PageReport(
                url=result.final_url,
                status=result.status,
                http_status=result.http_status,
                error=result.error,
            )
        )
        if not result.ok:
            r.note(f"{result.url}: {result.error or result.status}")
            return
        final = canonical(result.final_url)
        off_site = bool(r.pages) and registrable_domain(result.final_url) != r.site
        if off_site or final in {canonical(page.url) for page in r.pages}:
            return  # redirected elsewhere, or to a page already collected
        r.seen.add(final)
        try:
            page = clean_html(result.html, result.final_url)
        except Exception as exc:  # malformed markup must not cost us the whole domain
            r.note(f"could not parse {result.final_url}: {exc}")
            return
        r.pages.append(page)
        r.anchors += page.anchors

    async def _sitemap_links(self, r: Research) -> list[tuple[str, str]]:
        """Read the sitemap (following one level of index files) for unlinked pages."""
        root = f"https://{registrable_domain(r.home_url)}/sitemap.xml"
        locations = _sitemap_locations(await self._fetcher.get_text(root))
        nested = [url for url in locations if url.endswith(".xml")][:MAX_SITEMAP_FILES]
        for text in await asyncio.gather(*(self._fetcher.get_text(url) for url in nested)):
            locations += _sitemap_locations(text)
        return [(url, "") for url in locations if not url.endswith(".xml")]

    def _finalise(self, r: Research, duration: float) -> LeadRecord:
        record = LeadRecord(domain=r.domain, status=RunStatus.FAILED, pages=r.reports)
        record.contact_points = ground_contacts(r.pages)
        record.company_linkedin_url = next(
            (page.linkedin_company for page in r.pages if page.linkedin_company), None
        )
        own_confidence = 0.0
        if r.drafts:
            first = r.drafts[0]
            record.company_name = first.company_name
            record.company_overview = f"{_sentence(first.overview_what)} " + _sentence(
                first.overview_how
            )
            record.target_audience = first.target_audience
            record.leadership, dropped = r.leaders()
            for issue in dropped:
                r.note(issue)
            for email in ungrounded_emails(
                (e for draft in r.drafts for e in draft.contact_emails), record.contact_points
            ):
                r.note(f"dropped email not verified on site: {email}")
            for leader in record.leadership:
                if not leader.linkedin_url and leader.name in r.linkedin:
                    leader.linkedin_url = r.linkedin[leader.name]
                    leader.linkedin_source = "search"
            own_confidence = max(draft.confidence for draft in r.drafts)
        elif r.pages:
            record.company_overview = r.pages[0].description or None
            r.note("no LLM extraction; overview is the site's own meta description")

        if r.pages:
            record.status = RunStatus.SUCCESS if r.drafts else RunStatus.PARTIAL
            record.confidence_score, record.confidence_breakdown = score(
                record, r.reports, own_confidence
            )
        record.issues = r.issues
        record.usage = self._usage(r)
        record.duration_s = round(duration, 1)
        return record

    def _usage(self, r: Research) -> Usage:
        raw = estimate_tokens(sum(page.raw_chars for page in r.pages))
        sent = estimate_tokens(r.sent_chars)
        return Usage(
            provider=self._llm.provider if self._llm else None,
            model=self._llm.model if self._llm else None,
            llm_calls=r.usage.calls,
            input_tokens=r.usage.input_tokens,
            output_tokens=r.usage.output_tokens,
            estimated_cost_usd=self._llm.cost(r.usage) if self._llm else None,
            raw_html_tokens_est=raw,
            cleaned_tokens_est=sent,
            context_reduction_pct=round(100 * (1 - sent / raw), 2) if raw and sent else None,
        )


def _resolve(plan: LinkPlan, links: Sequence[Link], limit: int) -> list[str]:
    """Map IDs back to URLs. The model picks IDs, so it cannot invent an address."""
    valid = [i for i in dict.fromkeys(plan.link_ids) if 0 <= i < len(links)]
    return [links[i].url for i in valid[:limit]]


def _pack(pages: Sequence[CleanPage], budget: int) -> list[tuple[str, str]]:
    """Share the token budget; short pages pass their unused share on to longer ones."""
    allowance: dict[str, int] = {}
    remaining = budget
    for left, page in zip(
        range(len(pages), 0, -1), sorted(pages, key=lambda p: len(p.markdown)), strict=True
    ):
        allowance[page.url] = min(remaining // left, estimate_tokens(len(page.markdown)) + 1)
        remaining -= allowance[page.url]
    return [(page.url, fit_to_budget(page.markdown, allowance[page.url])) for page in pages]


def _sitemap_locations(xml: str) -> list[str]:
    return re.findall(r"<loc>\s*(?:<!\[CDATA\[)?\s*([^<\]\s]+)", xml)[:5_000]


def _sentence(text: str) -> str:
    text = text.strip()
    return text if text.endswith((".", "!", "?")) else f"{text}."
