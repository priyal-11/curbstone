from __future__ import annotations

import re

import pytest

from curbstone.cli import main

ANSI = re.compile(r"\x1b\[[0-9;]*m")


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", ANSI.sub("", text)).strip()


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("survey")
    assert main(["generate", "--seed", "4", "--out", str(path)]) == 0
    return path


def test_generate_writes_the_files(data_dir):
    assert (data_dir / "interviews.csv").exists()
    assert (data_dir / "ground_truth.json").exists()


def test_rank_prints_budget_rows_and_quality(data_dir, capsys):
    assert main(["rank", "--data", str(data_dir), "--budget", "12", "--truth"]) == 0
    out = _clean(capsys.readouterr().out)
    assert "standardised within region" in out
    assert len(re.findall(r"INT-\d{3} \w+ \d+\.\d{2}", out)) == 12
    assert re.search(r"quality: 8/8 planted fabricators in the top 12", out)


def test_rank_without_standardisation_says_so(data_dir, capsys):
    assert main(["rank", "--data", str(data_dir), "--no-region-standardize", "--truth"]) == 0
    out = _clean(capsys.readouterr().out)
    assert "pooled over all regions" in out
    match = re.search(r"honest rural interviewers in the list: (\d+)", out)
    assert match and int(match.group(1)) == 4


def test_explain_lists_every_indicator(data_dir, capsys):
    assert main(["explain", "INT-070", "--data", str(data_dir)]) == 0
    out = _clean(capsys.readouterr().out)
    assert out.startswith("INT-070 in Lakeside: rank")
    for name in ("median_duration", "short_share", "whipple", "off_hours"):
        assert name in out
    assert "interviews to revisit: HH-" in out


def test_explain_unknown_interviewer_fails(data_dir, capsys):
    assert main(["explain", "INT-999", "--data", str(data_dir)]) == 2
    assert "unknown interviewer" in capsys.readouterr().err


def test_pairs_reports_the_planted_copies(data_dir, capsys):
    assert main(["pairs", "--data", str(data_dir)]) == 0
    out = _clean(capsys.readouterr().out)
    match = re.search(r"(\d+) pairs with at least 90% identical answers", out)
    assert match and int(match.group(1)) == 62


def test_indicators_for_one_region(data_dir, capsys):
    assert main(["indicators", "--data", str(data_dir), "--region", "Upland"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 21
    assert main(["indicators", "--data", str(data_dir), "--region", "Nowhere"]) == 2


def test_missing_data_directory_is_a_clean_error(tmp_path, capsys):
    assert main(["rank", "--data", str(tmp_path / "none")]) == 1
    assert "run `curbstone generate` first" in capsys.readouterr().err
