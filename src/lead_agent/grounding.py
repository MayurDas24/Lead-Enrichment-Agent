"""Checks that every extracted fact is backed by crawled text, and scores the result."""

import re
from collections.abc import Iterable, Sequence

from lead_agent.cleaner import CleanPage, normalise_linkedin
from lead_agent.schemas import (
    ConfidenceBreakdown,
    ContactPoint,
    FetchStatus,
    Leader,
    LeadRecord,
    PageReport,
    PersonDraft,
    Relationship,
)
from lead_agent.search import fold, slug_matches

MAX_PEOPLE = 15
_CATEGORIES = {
    "sales": ("sales", "enterprise", "demo", "business"),
    "support": ("support", "help", "success", "care"),
    "press": ("press", "media", "pr"),
    "careers": ("careers", "jobs", "recruiting", "talent", "hr"),
    "security": ("security", "abuse", "trust"),
    "legal": ("legal", "privacy", "dpo", "gdpr", "compliance", "copyright", "dmca"),
    "general": ("info", "contact", "hello", "hi", "team", "office"),
}


def categorise_email(email: str) -> str:
    local = fold(email.split("@")[0]).split()
    for category, words in _CATEGORIES.items():
        if any(
            token.startswith(word) if len(word) > 3 else token == word
            for token in local
            for word in words
        ):
            return category
    return "other"


def ground_contacts(pages: Sequence[CleanPage]) -> list[ContactPoint]:
    """Emails come from the DOM, so none can be hallucinated."""
    found: dict[str, ContactPoint] = {}
    for page in pages:
        for email in sorted(page.emails):
            found.setdefault(
                email,
                ContactPoint(email=email, category=categorise_email(email), source_url=page.url),
            )
    return list(found.values())


def ungrounded_emails(claimed: Iterable[str], contacts: Sequence[ContactPoint]) -> list[str]:
    known = {c.email for c in contacts}
    return sorted({e.strip().lower() for e in claimed} - known)


def _works_elsewhere(employer: str | None, company_names: Iterable[str]) -> bool:
    stated = fold(employer or "").replace(" ", "")
    known = [fold(name).replace(" ", "") for name in company_names]
    return bool(stated) and not any(k and (k in stated or stated in k) for k in known)


def _full_name(name: str, pages: Sequence[CleanPage]) -> str | None:
    """Expand a lone first name if the pages show exactly one matching full name."""
    if len(name.split()) > 1:
        return name
    pattern = re.compile(rf"\b{re.escape(name)} [A-Z][\w'-]+")
    found = {match for page in pages for match in pattern.findall(page.markdown)}
    return found.pop() if len(found) == 1 else None


def _best_source(key: str, title: str | None, folded: Sequence[tuple[str, str]]) -> str | None:
    """Prefer pages showing the title close to the name, then pages that mention them most."""
    mentions = [(url, text) for url, text in folded if key and f" {key} " in text]
    mentions.sort(key=lambda page: -page[1].count(f" {key} "))  # stable: ties keep crawl order
    wanted = set(fold(title or "").split())
    for url, text in mentions:
        for match in re.finditer(f" {re.escape(key)} ", text):
            nearby = text[max(0, match.start() - 80) : match.end() + 80]
            if wanted and wanted <= set(nearby.split()):
                return url
    return mentions[0][0] if mentions else None


def ground_people(
    people: Sequence[PersonDraft], pages: Sequence[CleanPage], company_names: Sequence[str]
) -> tuple[list[Leader], list[str]]:
    """Keep people who work at the company and whose name really appears on a page."""
    folded = [(page.url, f" {fold(page.markdown)} ") for page in pages]
    profiles = {url for page in pages for url in page.linkedin_people}
    leaders: dict[str, Leader] = {}
    issues: list[str] = []
    ranked = sorted(people, key=lambda p: p.relationship is not Relationship.LEADERSHIP)
    for person in ranked:
        if person.relationship not in {Relationship.LEADERSHIP, Relationship.TEAM_MEMBER}:
            continue
        if _works_elsewhere(person.employer, company_names):
            issues.append(f"dropped {person.name}: page says they work at {person.employer}")
            continue
        name = _full_name(person.name.strip(), pages)
        if name is None:
            issues.append(f"dropped person without a full name: {person.name}")
            continue
        key = fold(name)
        source = _best_source(key, person.title, folded)
        if source is None:
            issues.append(f"dropped person not found in crawled text: {person.name}")
            continue
        profile = normalise_linkedin(person.linkedin_url or "")
        linkedin = profile[1] if profile and profile[1] in profiles else None
        if person.linkedin_url and not linkedin:
            issues.append(f"dropped unverified LinkedIn URL for {person.name}")
        if not linkedin:  # the model overlooked a profile that the site itself links to
            linkedin = next((u for u in sorted(profiles) if slug_matches(u, name)), None)
        if key not in leaders:
            leaders[key] = Leader(
                name=name,
                title=person.title,
                linkedin_url=linkedin,
                linkedin_source="website" if linkedin else None,
                source_url=source,
            )
    return list(leaders.values())[:MAX_PEOPLE], issues


def score(
    record: LeadRecord, reports: Sequence[PageReport], self_assessment: float
) -> tuple[float, ConfidenceBreakdown]:
    """Blend measurable completeness with the model's own estimate.

    Self-reported LLM confidence is poorly calibrated, so it carries only 25%.
    """
    with_profile = sum(1 for leader in record.leadership if leader.linkedin_url)
    titled = any(leader.title for leader in record.leadership)
    completeness = (
        0.20 * bool(record.company_overview)
        + 0.15 * bool(record.target_audience)
        + 0.25 * bool(record.contact_points)
        + 0.25 * bool(record.leadership) * (1.0 if titled else 0.5)
        + 0.15 * (with_profile / len(record.leadership) if record.leadership else 0)
    )
    healthy = sum(1 for r in reports if r.status is FetchStatus.OK)
    crawl_health = healthy / len(reports) if reports else 0.0
    own = min(max(self_assessment, 0.0), 1.0)
    breakdown = ConfidenceBreakdown(
        completeness=round(completeness, 2),
        crawl_health=round(crawl_health, 2),
        model_self_assessment=round(own, 2),
    )
    return round(0.60 * completeness + 0.15 * crawl_health + 0.25 * own, 2), breakdown
