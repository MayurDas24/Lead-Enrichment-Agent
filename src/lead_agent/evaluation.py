"""Score agent output against a hand-checked answer key."""

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from lead_agent.cleaner import normalise_linkedin
from lead_agent.schemas import Leader, LeadRecord
from lead_agent.search import fold

_ABBREVIATIONS = {
    "ceo": "chief executive officer",
    "cto": "chief technology officer",
    "cfo": "chief financial officer",
    "coo": "chief operating officer",
}


class KeyModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ExpectedEmail(KeyModel):
    value: str
    required: bool = True
    evidence: str


class ExpectedPerson(KeyModel):
    name: str
    title_keywords: list[str] = Field(default_factory=list)
    linkedin: str | None = None
    required: bool = True
    evidence: str


class ExpectedCompany(KeyModel):
    emails: list[ExpectedEmail]
    people: list[ExpectedPerson]


class AnswerKey(KeyModel):
    verified_by: str = ""
    verified_on: str = ""
    companies: dict[str, ExpectedCompany]


class Verdict(StrEnum):
    CORRECT = "correct"
    WRONG = "wrong"
    MISSED = "missed"
    UNCHECKED = "unchecked"  # the key says nothing about this fact


@dataclass(frozen=True)
class Check:
    kind: str  # email | person | title | linkedin
    subject: str
    value: str
    verdict: Verdict
    source_url: str
    note: str = ""
    required: bool = True


@dataclass(frozen=True)
class Score:
    correct: int
    wrong: int
    missed: int
    required_found: int

    @property
    def precision(self) -> float | None:
        """Of the facts reported, how many are right?"""
        reported = self.correct + self.wrong
        return self.correct / reported if reported else None

    @property
    def recall(self) -> float | None:
        """Of the facts the key requires, how many were found?"""
        required = self.required_found + self.missed
        return self.required_found / required if required else None


@dataclass
class CompanyEvaluation:
    record: LeadRecord
    has_key: bool
    checks: list[Check] = field(default_factory=list)


def tally(checks: Iterable[Check]) -> Score:
    items = list(checks)

    def count(verdict: Verdict) -> int:
        return sum(1 for check in items if check.verdict is verdict)

    return Score(
        correct=count(Verdict.CORRECT),
        wrong=count(Verdict.WRONG),
        missed=count(Verdict.MISSED),
        required_found=sum(1 for c in items if c.verdict is Verdict.CORRECT and c.required),
    )


def evaluate(records: Sequence[LeadRecord], key: AnswerKey) -> list[CompanyEvaluation]:
    results = []
    for record in records:
        expected = key.companies.get(record.domain)
        checks = _emails(record, expected) + _people(record, expected)
        results.append(CompanyEvaluation(record, expected is not None, checks))
    return results


def _emails(record: LeadRecord, expected: ExpectedCompany | None) -> list[Check]:
    known = {e.value.lower(): e for e in expected.emails} if expected else {}
    checks = []
    for contact in record.contact_points:
        match = known.pop(contact.email.lower(), None)
        checks.append(
            Check(
                kind="email",
                subject=contact.email,
                value=contact.email,
                verdict=_verdict(match is not None, expected),
                source_url=contact.source_url,
                note="" if match or not expected else "not in the answer key",
                required=match.required if match else True,
            )
        )
    return checks + [
        Check("email", e.value, e.value, Verdict.MISSED, e.evidence)
        for e in known.values()
        if e.required
    ]


def _people(record: LeadRecord, expected: ExpectedCompany | None) -> list[Check]:
    known = {fold(p.name): p for p in expected.people} if expected else {}
    checks = []
    for leader in record.leadership:
        match = known.pop(fold(leader.name), None)
        checks.append(
            Check(
                kind="person",
                subject=leader.name,
                value=leader.name,
                verdict=_verdict(match is not None, expected),
                source_url=leader.source_url,
                note="" if match or not expected else "not in the answer key",
                required=match.required if match else True,
            )
        )
        # Details of an unknown person cannot be judged, and would double-count the error.
        checks += _title(leader, match) + _linkedin(leader, match)
    return checks + [
        Check("person", p.name, p.name, Verdict.MISSED, p.evidence)
        for p in known.values()
        if p.required
    ]


def _title(leader: Leader, match: ExpectedPerson | None) -> list[Check]:
    wanted = match.title_keywords if match else []
    if not leader.title:
        if match is None or not wanted:
            return []
        missing = f"title containing {', '.join(wanted)}"
        return [Check("title", leader.name, missing, Verdict.MISSED, match.evidence)]
    if not wanted:
        verdict = Verdict.UNCHECKED
    else:
        words = _expand(leader.title)
        good = all(_expand(keyword) <= words for keyword in wanted)
        verdict = Verdict.CORRECT if good else Verdict.WRONG
    return [Check("title", leader.name, leader.title, verdict, leader.source_url)]


def _expand(text: str) -> set[str]:
    """Compare 'CFO' and 'Chief Financial Officer' as equal."""
    folded = fold(text)
    for short, full in _ABBREVIATIONS.items():
        folded = re.sub(rf"\b{short}\b", full, folded)
    return set(folded.split())


def _linkedin(leader: Leader, match: ExpectedPerson | None) -> list[Check]:
    wanted = normalise_linkedin(match.linkedin) if match and match.linkedin else None
    if not leader.linkedin_url:
        if wanted is None:
            return []
        return [Check("linkedin", leader.name, wanted[1], Verdict.MISSED, wanted[1])]
    if wanted is None:
        verdict = Verdict.UNCHECKED
    else:
        same = normalise_linkedin(leader.linkedin_url) == wanted
        verdict = Verdict.CORRECT if same else Verdict.WRONG
    note = "found by web search" if leader.linkedin_source == "search" else ""
    return [Check("linkedin", leader.name, leader.linkedin_url, verdict, leader.linkedin_url, note)]


def _verdict(matched: bool, expected: ExpectedCompany | None) -> Verdict:
    if expected is None:
        return Verdict.UNCHECKED
    return Verdict.CORRECT if matched else Verdict.WRONG
