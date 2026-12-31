"""Command-line entry point."""

import asyncio
import io
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table

from lead_agent.agent import LeadAgent
from lead_agent.browser import BrowserFetcher
from lead_agent.config import Settings
from lead_agent.evaluation import AnswerKey, evaluate, tally
from lead_agent.llm import LLMClient, create_llm
from lead_agent.output import read_records, write_records
from lead_agent.report import percent, render_report
from lead_agent.schemas import LeadRecord, RunStatus
from lead_agent.search import LinkedInFinder

app = typer.Typer(add_completion=False, no_args_is_help=True)

# Windows consoles and pipes often default to cp1252, where printing model output such as a
# non-breaking hyphen raises UnicodeEncodeError and would kill the batch.
for _stream in (sys.stdout, sys.stderr):
    if isinstance(_stream, io.TextIOWrapper):
        _stream.reconfigure(encoding="utf-8", errors="replace")

console = Console()
log = logging.getLogger(__name__)


@app.command()
def run(
    domains: Annotated[list[str] | None, typer.Argument(help="Domains, e.g. postman.com")] = None,
    file: Annotated[
        Path | None, typer.Option("--file", "-f", exists=True, help="One domain per line.")
    ] = None,
    output: Annotated[
        list[Path] | None, typer.Option("--output", "-o", help=".json or .csv; repeatable.")
    ] = None,
    no_llm: Annotated[bool, typer.Option("--no-llm", help="Crawl only; no API key.")] = False,
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Research company domains and write structured lead intelligence."""
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(message)s",
        handlers=[RichHandler(console=console, show_path=False)],
    )
    targets = list(domains or [])
    if file:
        lines = (line.split("#")[0].strip() for line in file.read_text("utf-8").splitlines())
        targets += [line for line in lines if line]
    targets = list(dict.fromkeys(targets))
    if not targets:
        raise typer.BadParameter("give at least one domain, or --file")

    try:
        settings = Settings()
        llm = None if no_llm else create_llm(settings)
    except (ValueError, ValidationError) as exc:
        console.print(f"[red]Configuration error:[/red] {exc}", highlight=False)
        raise typer.Exit(2) from None

    paths = output or [Path("output/output.json")]
    console.print("Starting the browser. Press Ctrl+C to stop.")
    try:
        records = asyncio.run(_run(targets, settings, llm, paths))
    except KeyboardInterrupt:
        # Half-closed browser pipes report harmless errors while the process exits.
        sys.unraisablehook = lambda _: None
        logging.getLogger("asyncio").disabled = True
        console.print("[yellow]Stopped by Ctrl+C.[/yellow] Finished domains were already saved.")
        raise typer.Exit(130) from None
    _print_summary(records, paths)
    if all(record.status is RunStatus.FAILED for record in records):
        raise typer.Exit(1)


@app.command(name="eval")
def evaluate_output(
    results: Annotated[Path, typer.Option("--input", "-i", help="JSON written by 'run'.")] = Path(
        "output/output.json"
    ),
    key: Annotated[Path, typer.Option("--key", "-k", help="Answer key.")] = Path(
        "eval/golden.json"
    ),
    report: Annotated[Path, typer.Option("--report", "-r", help="HTML report to write.")] = Path(
        "output/report.html"
    ),
) -> None:
    """Score saved results against the answer key and write an HTML evidence report."""
    try:
        answers = AnswerKey.model_validate_json(key.read_text("utf-8"))
        evaluations = evaluate(read_records(results), answers)
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(render_report(evaluations, answers), encoding="utf-8")
    except (OSError, ValueError) as exc:
        console.print(f"[red]Evaluation error:[/red] {exc}", highlight=False)
        raise typer.Exit(2) from None

    table = Table(title="QA scorecard")
    for column in ("Domain", "Precision", "Recall", "Correct", "Wrong", "Missed"):
        table.add_column(column)
    total = tally(check for item in evaluations for check in item.checks)
    rows = [(item.record.domain, tally(item.checks)) for item in evaluations]
    for name, row in [*rows, ("all", total)]:
        table.add_row(
            name,
            percent(row.precision),
            percent(row.recall),
            str(row.correct),
            str(row.wrong),
            str(row.missed),
        )
    console.print(table)
    if not answers.verified_by:
        console.print("[yellow]Draft answer key:[/yellow] no person has confirmed it yet.")
    console.print(f"Report: {report}", highlight=False)


async def _run(
    domains: Sequence[str], settings: Settings, llm: LLMClient | None, paths: Sequence[Path]
) -> list[LeadRecord]:
    finder = LinkedInFinder.from_settings(settings)
    gate = asyncio.Semaphore(settings.concurrency)
    results: dict[str, LeadRecord] = {}

    async with BrowserFetcher(settings.page_timeout_s) as fetcher:
        agent = LeadAgent(settings, fetcher, llm, finder)

        async def research(domain: str) -> None:
            async with gate:
                console.print(f"[cyan]>[/cyan] {domain}")
                record = await agent.run_domain(domain)
            results[domain] = record
            console.print(f"[cyan]<[/cyan] {domain}: {record.status} in {record.duration_s}s")
            # Save after every domain, in input order, so an interrupted batch keeps its work.
            _save([results[d] for d in domains if d in results], paths)

        try:
            await asyncio.gather(*(research(domain) for domain in domains))
        finally:
            if finder:
                await finder.aclose()
            if llm:
                await llm.aclose()
    return [results[domain] for domain in domains]


def _save(records: Sequence[LeadRecord], paths: Sequence[Path]) -> None:
    """A locked file (such as a CSV open in Excel) must not stop the batch or other outputs."""
    for path in paths:
        try:
            write_records(records, path)
        except OSError as exc:
            log.error("could not write %s: %s", path, exc)


def _print_summary(records: Sequence[LeadRecord], paths: Sequence[Path]) -> None:
    table = Table(title="Lead enrichment")
    for column in ("Domain", "Status", "Confidence", "Emails", "People", "Pages", "Tokens", "Cost"):
        table.add_column(column)
    for r in records:
        cost = r.usage.estimated_cost_usd
        table.add_row(
            r.domain,
            r.status,
            f"{r.confidence_score:.2f}",
            str(len(r.contact_points)),
            str(len(r.leadership)),
            f"{sum(p.status == 'ok' for p in r.pages)}/{len(r.pages)}",
            f"{r.usage.input_tokens:,} in / {r.usage.output_tokens:,} out",
            "n/a" if cost is None else f"${cost:.4f}",
        )
    console.print(table)
    known = [r.usage.estimated_cost_usd for r in records if r.usage.estimated_cost_usd is not None]
    if known:
        console.print(f"Total estimated LLM cost: ${sum(known):.4f}")
    console.print("Saved: " + ", ".join(str(path) for path in paths), highlight=False)
