"""Data contracts: what the LLM must return, and what the pipeline outputs."""

from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

# --------------------------------------------------------------------------- #
# LLM-facing schemas. Kept free of defaults and numeric bounds so they are valid
# in every provider's strict JSON Schema mode; bounds are enforced afterwards.
# --------------------------------------------------------------------------- #


class Relationship(StrEnum):
    """How a person on the page relates to the company being researched."""

    LEADERSHIP = "leadership"
    TEAM_MEMBER = "team_member"
    INVESTOR_OR_ADVISOR = "investor_or_advisor"
    CUSTOMER_OR_PARTNER = "customer_or_partner"
    UNCLEAR = "unclear"


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PersonDraft(StrictModel):
    name: str = Field(
        description="Full name exactly as printed. If the page also shows a short form, such as "
        "a first-name signature, use the longest form (often in the byline)."
    )
    employer: str | None = Field(
        description="Organisation printed beside this person's name or title, e.g. 'Good Tape' in "
        "'Jo Doe, Co-founder, Good Tape'. Null if none is printed."
    )
    title: str | None = Field(description="Role at the target company, or null if not stated.")
    relationship: Relationship = Field(
        description="Relationship to the TARGET company. A 'Founder' of another company who "
        "backs the target is investor_or_advisor; someone quoted in a testimonial is "
        "customer_or_partner."
    )
    linkedin_url: str | None = Field(
        description="LinkedIn profile URL printed next to this person, or null. Never guess."
    )


class ExtractionDraft(StrictModel):
    company_name: str = Field(description="Brand name of the target company.")
    overview_what: str = Field(description="One complete sentence: what the company does.")
    overview_how: str = Field(
        description="One complete sentence on how it works or what sets it apart. Add new "
        "information; do not restate overview_what."
    )
    target_audience: str = Field(
        description="Who the product is built for, specific about role and use case."
    )
    contact_emails: list[str] = Field(description="Public company emails printed on the pages.")
    people: list[PersonDraft] = Field(
        description="Leadership, team members and company blog authors. At most 10."
    )
    confidence: float = Field(
        description="0.0-1.0: how well the supplied text supports the answers above."
    )


class LinkPlan(StrictModel):
    reasoning: str = Field(description="One short sentence explaining the choice.")
    link_ids: list[int] = Field(description="IDs of the links to open, most useful first.")


# --------------------------------------------------------------------------- #
# Output schemas.
# --------------------------------------------------------------------------- #


class RunStatus(StrEnum):
    SUCCESS = "success"
    PARTIAL = "partial"
    FAILED = "failed"


class FetchStatus(StrEnum):
    OK = "ok"
    NOT_FOUND = "not_found"
    BLOCKED = "blocked"
    TIMEOUT = "timeout"
    HTTP_ERROR = "http_error"
    NETWORK_ERROR = "network_error"
    ROBOTS_DISALLOWED = "robots_disallowed"
    EMPTY = "empty"


class ContactPoint(BaseModel):
    email: str
    category: str
    source_url: str


class Leader(BaseModel):
    name: str
    title: str | None
    linkedin_url: str | None = None
    linkedin_source: str | None = Field(default=None, description="'website' or 'search'")
    source_url: str


class PageReport(BaseModel):
    url: str
    status: FetchStatus
    http_status: int | None = None
    error: str | None = None


class ConfidenceBreakdown(BaseModel):
    completeness: float
    crawl_health: float
    model_self_assessment: float


class Usage(BaseModel):
    provider: str | None = None
    model: str | None = None
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float | None = None
    raw_html_tokens_est: int = 0
    cleaned_tokens_est: int = 0
    context_reduction_pct: float | None = None


class LeadRecord(BaseModel):
    domain: str
    status: RunStatus
    company_name: str | None = None
    company_overview: str | None = None
    target_audience: str | None = None
    contact_points: list[ContactPoint] = Field(default_factory=list)
    leadership: list[Leader] = Field(default_factory=list)
    company_linkedin_url: str | None = None
    confidence_score: float = Field(default=0.0, ge=0.0, le=1.0)
    confidence_breakdown: ConfidenceBreakdown | None = None
    pages: list[PageReport] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    duration_s: float = 0.0
    scraped_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
