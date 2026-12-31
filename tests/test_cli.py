"""CLI safety: neither the console nor a locked file may stop a batch."""

import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from lead_agent import cli
from lead_agent.cli import _save
from lead_agent.schemas import LeadRecord, RunStatus


def test_cp1252_console_does_not_crash() -> None:
    """Regression: a non-breaking hyphen in a log line killed a run on Windows."""
    result = subprocess.run(
        [sys.executable, "-c", "from lead_agent.cli import console; console.print('a\\u2011b')"],
        env={**os.environ, "PYTHONIOENCODING": "cp1252"},
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr.decode()


def test_unwritable_output_does_not_stop_other_outputs(tmp_path: Path) -> None:
    locked = tmp_path / "locked.csv"
    locked.mkdir()  # replacing a directory fails on every platform
    good = tmp_path / "good.json"
    _save([LeadRecord(domain="acme.com", status=RunStatus.FAILED)], [locked, good])
    assert good.exists()


def test_ctrl_c_exits_with_a_clear_message(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression: Ctrl+C during browser start-up printed only asyncio pipe tracebacks."""

    async def interrupted(*_: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(sys, "unraisablehook", sys.unraisablehook)  # restored after the test
    monkeypatch.setattr(logging.getLogger("asyncio"), "disabled", False)
    monkeypatch.setattr(cli, "_run", interrupted)
    with cli.console.capture() as captured:
        result = CliRunner().invoke(cli.app, ["run", "acme.com", "--no-llm"])
    assert result.exit_code == 130
    assert "Stopped by Ctrl+C" in captured.get()
