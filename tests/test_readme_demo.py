"""The README's demo block must be the exact output of ``walkforward-lab demo``."""

import re
from pathlib import Path

import pytest

from walkforward_lab.cli import main

README = Path(__file__).resolve().parents[1] / "README.md"
BLOCK = re.compile(r"<!-- demo-output:start -->\n```text\n(.*?)```\n<!-- demo-output:end -->", re.S)


def test_readme_demo_block_matches_live_output(capsys: pytest.CaptureFixture[str]) -> None:
    match = BLOCK.search(README.read_text(encoding="utf-8"))
    assert match is not None, "README is missing the demo-output block"
    assert main(["demo"]) == 0
    assert capsys.readouterr().out == match.group(1)
