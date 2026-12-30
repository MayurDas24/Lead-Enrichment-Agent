"""Scorecard arithmetic, the shipped answer key, and safe HTML rendering."""

from pathlib import Path

from typer.testing import CliRunner

from lead_agent.cli import app
from lead_agent.evaluation import AnswerKey, Verdict, evaluate, tally
from lead_agent.output import write_records
from lead_agent.report import render_report
from lead_agent.schemas import ContactPoint, Leader, LeadRecord, RunStatus

GOLDEN = Path(__file__).parents[1] / "eval" / "golden.json"
WEB = "https://acme.com/x"
KEY = AnswerKey.model_validate(
    {
        "companies": {
            "acme.com": {
                "emails": [
                    {"value": "info@acme.com", "evidence": WEB},
                    {"value": "sales@acme.com", "evidence": WEB},
                    {"value": "jobs@acme.com", "required": False, "evidence": WEB},
                ],
                "people": [
                    {
                        "name": "Ada Li",
                        "title_keywords": ["cfo"],
                        "linkedin": "https://linkedin.com/in/ada-li",
                        "evidence": WEB,
                    },
                    {"name": "Bo Ek", "evidence": WEB},
                ],
            }
        }
    }
)


def email(value: str) -> ContactPoint:
    return ContactPoint(email=value, category="other", source_url=WEB)


def record(**kwargs: object) -> LeadRecord:
    return LeadRecord(domain="acme.com", status=RunStatus.SUCCESS, **kwargs)  # type: ignore[arg-type]


def test_every_verdict_and_the_totals() -> None:
    result = record(
        contact_points=[email("info@acme.com"), email("jobs@acme.com"), email("x@y.com")],
        leadership=[
            Leader(
                name="Ada Li",
                title="Chief Financial Officer",
                linkedin_url="https://www.linkedin.com/in/someone-else",
                source_url=WEB,
            ),
            Leader(name="Jakob Steinn", title="Co-founder", source_url=WEB),
        ],
    )
    [evaluation] = evaluate([result], KEY)
    verdicts = {(c.kind, c.subject): c.verdict for c in evaluation.checks}
    assert verdicts == {
        ("email", "info@acme.com"): Verdict.CORRECT,
        ("email", "jobs@acme.com"): Verdict.CORRECT,
        ("email", "x@y.com"): Verdict.WRONG,
        ("email", "sales@acme.com"): Verdict.MISSED,
        ("person", "Ada Li"): Verdict.CORRECT,
        ("title", "Ada Li"): Verdict.CORRECT,  # CFO == Chief Financial Officer
        ("linkedin", "Ada Li"): Verdict.WRONG,
        ("person", "Jakob Steinn"): Verdict.WRONG,
        ("title", "Jakob Steinn"): Verdict.UNCHECKED,
        ("person", "Bo Ek"): Verdict.MISSED,
    }
    score = tally(evaluation.checks)
    assert (score.correct, score.wrong, score.missed) == (4, 3, 2)
    assert score.precision == 4 / 7
    assert score.recall == 3 / 5  # the optional email does not inflate recall


def test_company_without_a_key_is_not_scored() -> None:
    other = LeadRecord(domain="new.com", status=RunStatus.SUCCESS, contact_points=[email("a@b.c")])
    [evaluation] = evaluate([other], KEY)
    assert tally(evaluation.checks).precision is None
    assert "No answer key" in render_report([evaluation], KEY)


def test_report_escapes_untrusted_text_and_links() -> None:
    hostile = record(
        company_name="<script>alert(1)</script>",
        leadership=[Leader(name="<img src=x>", title=None, source_url="javascript:alert(1)")],
    )
    html = render_report(evaluate([hostile], KEY), KEY)
    assert "<script>" not in html
    assert "<img" not in html
    assert 'href="javascript' not in html
    assert "Draft answer key" in html


def test_shipped_key_is_valid_and_has_evidence() -> None:
    key = AnswerKey.model_validate_json(GOLDEN.read_text("utf-8"))
    assert set(key.companies) == {"postman.com", "supabase.com", "vapi.ai"}
    for company in key.companies.values():
        assert all(item.evidence.startswith("https://") for item in company.emails)
        assert all(item.evidence.startswith("https://") for item in company.people)


def test_eval_command(tmp_path: Path) -> None:
    data, report = tmp_path / "in.json", tmp_path / "r.html"
    write_records([record(contact_points=[email("info@acme.com")])], data)
    args = ["eval", "-k", str(GOLDEN), "-r", str(report)]
    assert CliRunner().invoke(app, [*args, "-i", str(data)]).exit_code == 0
    assert report.exists()
    assert CliRunner().invoke(app, [*args, "-i", str(tmp_path / "absent.json")]).exit_code == 2
