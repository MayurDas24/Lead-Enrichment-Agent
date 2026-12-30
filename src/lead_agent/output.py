"""Write results to JSON or CSV."""

import csv
import io
import json
from collections.abc import Sequence
from pathlib import Path

from lead_agent.schemas import LeadRecord


def write_records(records: Sequence[LeadRecord], path: Path) -> None:
    """Write atomically, so an interrupted run never leaves a truncated file."""
    text = _to_csv(records) if path.suffix.lower() == ".csv" else _to_json(records)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8", newline="")
    temporary.replace(path)


def read_records(path: Path) -> list[LeadRecord]:
    return [LeadRecord.model_validate(row) for row in json.loads(path.read_text("utf-8"))]


def _to_json(records: Sequence[LeadRecord]) -> str:
    return json.dumps([r.model_dump(mode="json") for r in records], indent=2, ensure_ascii=False)


def _safe(value: object) -> object:
    """Neutralise spreadsheet formulas, since cell text comes from untrusted websites."""
    if isinstance(value, str) and value.startswith(("=", "+", "-", "@", "\t", "\r")):
        return f"'{value}"
    return value


def _to_csv(records: Sequence[LeadRecord]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(
        ["domain", "status", "company_name", "company_overview", "target_audience", "emails",
         "leadership", "confidence_score", "input_tokens", "output_tokens", "estimated_cost_usd"]
    )  # fmt: skip
    for r in records:
        people = "; ".join(
            " | ".join(filter(None, (p.name, p.title, p.linkedin_url))) for p in r.leadership
        )
        row = [
            r.domain, r.status, r.company_name, r.company_overview, r.target_audience,
            "; ".join(c.email for c in r.contact_points), people, r.confidence_score,
            r.usage.input_tokens, r.usage.output_tokens, r.usage.estimated_cost_usd,
        ]  # fmt: skip
        writer.writerow([_safe(value) for value in row])
    return buffer.getvalue()
