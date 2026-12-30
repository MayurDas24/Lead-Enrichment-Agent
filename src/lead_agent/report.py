"""Render an evaluation as one self-contained HTML page."""

from collections.abc import Sequence
from html import escape

from lead_agent.evaluation import AnswerKey, Check, CompanyEvaluation, Score, Verdict, tally

_BADGES = {
    Verdict.CORRECT: ("good", "&#10003;", "Correct"),
    Verdict.WRONG: ("critical", "&#10007;", "Wrong"),
    Verdict.MISSED: ("warning", "!", "Missed"),
    Verdict.UNCHECKED: ("neutral", "?", "Not in key"),
}
_KINDS = {"email": "Email", "person": "Person", "title": "Title", "linkedin": "LinkedIn"}

_CSS = """
:root{--page:#f6f6f6;--card:#fff;--ink:#191919;--muted:#666;--line:#e7e7e7;
--good:#0aac23;--critical:#dc3c3d;--warning:#fbb315;--neutral:#c2c2c2}
@media(prefers-color-scheme:dark){:root{--page:#101010;--card:#191919;--ink:#efefef;
--muted:#9c9c9c;--line:#303030;--neutral:#474747}}
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--ink);font:15px/1.5 system-ui,sans-serif}
main{max-width:960px;margin:0 auto;padding:32px 16px 64px}
h1{font-size:26px;margin:0}h2{font-size:19px;margin:0}
a{color:inherit;text-underline-offset:3px;overflow-wrap:anywhere}
.muted{color:var(--muted);font-size:13px}
.notice{border-left:4px solid var(--warning);background:var(--card);padding:12px 16px;margin:20px 0}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:20px 0}
.tile,.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:16px}
.tile strong{display:block;font-size:30px;line-height:1.2}
.card{margin-top:20px}.head{display:flex;flex-wrap:wrap;gap:4px 16px;align-items:baseline}
.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;margin-top:12px}
th,td{text-align:left;vertical-align:top;padding:8px 12px 8px 0;border-top:1px solid var(--line)}
th{color:var(--muted);font-size:13px;font-weight:500}
.badge{white-space:nowrap}.icon{display:inline-block;width:20px;height:20px;margin-right:6px;
border-radius:50%;text-align:center;font:700 12px/20px system-ui;color:#fff}
.good{background:var(--good)}.critical{background:var(--critical)}
.warning{background:var(--warning);color:#0b0b0b}.neutral{background:var(--neutral);color:#0b0b0b}
"""


def percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def _link(url: str, label: str) -> str:
    """URLs come from crawled sites, so only http(s) may become a live link."""
    if not url.startswith(("https://", "http://")):
        return escape(label)
    return f'<a href="{escape(url)}" rel="noopener noreferrer" target="_blank">{escape(label)}</a>'


def _tile(label: str, value: str, hint: str) -> str:
    return (
        f'<div class="tile"><span class="muted">{escape(label)}</span>'
        f'<strong>{escape(value)}</strong><span class="muted">{escape(hint)}</span></div>'
    )


def _row(check: Check) -> str:
    style, icon, label = _BADGES[check.verdict]
    who = f"{check.subject}: " if check.kind in {"title", "linkedin"} else ""
    note = f'<div class="muted">{escape(check.note)}</div>' if check.note else ""
    source = "profile" if check.kind == "linkedin" else check.source_url.split("://")[-1]
    return (
        f'<tr><td class="badge"><span class="icon {style}" aria-hidden="true">{icon}</span>{label}'
        f"</td><td>{_KINDS[check.kind]}</td><td>{escape(who + check.value)}{note}</td>"
        f"<td>{_link(check.source_url, source)}</td></tr>"
    )


def _card(result: CompanyEvaluation) -> str:
    record, score = result.record, tally(result.checks)
    name = escape(record.company_name or record.domain)
    summary = (
        f"Precision {percent(score.precision)} &middot; Recall {percent(score.recall)}"
        if result.has_key
        else "No answer key for this company, so nothing is scored"
    )
    rows = "".join(_row(check) for check in result.checks)
    issues = "".join(f"<li>{escape(issue)}</li>" for issue in record.issues)
    return (
        f'<section class="card"><div class="head"><h2>{name}</h2>'
        f"{_link(f'https://{record.domain}', record.domain)}"
        f'<span class="muted">{summary} &middot; Agent confidence {record.confidence_score:.2f}'
        f"</span></div><p>{escape(record.company_overview or 'No overview extracted.')}</p>"
        f"<p><b>Built for:</b> {escape(record.target_audience or 'Not extracted.')}</p>"
        '<div class="scroll"><table><thead><tr><th>Result</th><th>Fact</th><th>Value</th>'
        f"<th>Evidence</th></tr></thead><tbody>{rows}</tbody></table></div>"
        + (f"<details><summary>Agent issues</summary><ul>{issues}</ul></details>" if issues else "")
        + "</section>"
    )


def render_report(results: Sequence[CompanyEvaluation], key: AnswerKey) -> str:
    total: Score = tally(check for result in results for check in result.checks)
    costs = [r.record.usage.estimated_cost_usd for r in results]
    known = [cost for cost in costs if cost is not None]
    if key.verified_by:
        when = f" on {key.verified_on}" if key.verified_on else ""
        status = f'<p class="muted">Answer key checked by {escape(key.verified_by + when)}.</p>'
    else:
        status = (
            '<p class="notice"><b>Draft answer key.</b> No person has confirmed it yet, so treat '
            "these scores as provisional.</p>"
        )
    scored = sum(result.has_key for result in results)
    reported = total.correct + total.wrong
    required = total.required_found + total.missed
    tiles = "".join(
        [
            _tile("Precision", percent(total.precision), f"{total.correct} of {reported} reported"),
            _tile(
                "Recall", percent(total.recall), f"{total.required_found} of {required} expected"
            ),
            _tile("Wrong", str(total.wrong), "reported, not in key"),
            _tile("Missed", str(total.missed), "in key, not reported"),
            _tile(
                "LLM cost", f"${sum(known):.4f}" if known else "n/a", f"{len(results)} companies"
            ),
        ]
    )
    return (
        '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>Lead enrichment QA report</title><style>{_CSS}</style></head><body><main>"
        f"<h1>Lead enrichment QA report</h1>{status}"
        f'<div class="tiles">{tiles}</div>'
        f'<p class="muted">Scores cover emails, people, titles and LinkedIn URLs for {scored} '
        "companies with an answer key. This is a regression check on a small sample, not an "
        "estimate of accuracy on other sites. Summaries are not scored.</p>"
        f"{''.join(_card(result) for result in results)}</main></body></html>"
    )
