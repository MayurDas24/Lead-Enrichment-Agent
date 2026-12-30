"""CLI safety: neither the console nor a locked file may stop a batch."""

import os
import subprocess
import sys
from pathlib import Path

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
