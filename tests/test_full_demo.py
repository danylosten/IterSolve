"""Check that the documented example connects the three IterSolve modules."""

import os
from pathlib import Path
import subprocess
import sys


def test_full_demo_runs_and_saves_plot(tmp_path):
    plot = tmp_path / "figures" / "residual.png"
    project_root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-m", "examples.full_demo", "--output", str(plot)],
        cwd=project_root,
        env={**os.environ, "MPLBACKEND": "Agg"},
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
        timeout=60,
    )

    assert "κ₂(A)" in result.stdout
    assert result.stdout.count("збіжність = так") == 3
    rows = [line.split("|") for line in result.stdout.splitlines() if "| Yes" in line]
    assert len(rows) == 4
    assert all(float(row[4]) <= 1e-8 for row in rows)
    assert plot.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
