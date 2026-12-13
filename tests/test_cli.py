import math

import pytest

from walkforward_lab.causality import CheckResult
from walkforward_lab.cli import build_parser, main
from walkforward_lab.report import causal_report, fmt


def test_check_causal_command_passes(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["check-causal", "--n", "500", "--cuts", "8"]) == 0
    out = capsys.readouterr().out
    assert "All components behaved as expected." in out
    assert out.count(" ok\n") == 6


def test_causal_report_flags_unexpected_results() -> None:
    results = [CheckResult("leaky thing", False, True, "prefix-stable at every cut")]
    text = causal_report(results, 100, 5)
    assert "UNEXPECTED" in text
    assert text.endswith("Harness found unexpected behaviour.\n")


def test_parser_requires_a_command() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


@pytest.mark.parametrize(
    ("value", "digits", "expected"),
    [
        (-0.001, 2, "0.00"),
        (-0.006, 2, "-0.01"),
        (1.234, 1, "1.2"),
        (math.nan, 2, "n/a"),
        (math.inf, 2, "inf"),
        (-math.inf, 2, "-inf"),
    ],
)
def test_fmt_never_prints_negative_zero(value: float, digits: int, expected: str) -> None:
    assert fmt(value, digits) == expected
