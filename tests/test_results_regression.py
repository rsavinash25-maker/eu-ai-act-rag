"""Regression gate on the committed evaluation results.

The README's headline numbers come from these files. If a re-run is committed that makes the
main configuration worse, or the files stop matching what the README claims, this test fails.
"""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def load(name):
    rows = [json.loads(l) for l in (RESULTS / name).read_text(encoding="utf-8").splitlines() if l.strip()]
    return rows


def correct_rate(rows):
    ans = [r for r in rows if r["answerable"]]
    return sum(r["verdict"] == "correct" for r in ans) / len(ans)


@pytest.mark.parametrize("name", sorted(p.name for p in RESULTS.glob("*.jsonl")))
def test_every_result_file_covers_the_full_question_set(name):
    rows = load(name)
    assert len(rows) == 30
    assert {"verdict", "grounded", "answerable"} <= rows[0].keys()


def test_article_chunks_with_reranker_reach_73_percent():
    assert round(100 * correct_rate(load("docs_struct_cs1000_ov100_k4_rerank.jsonl"))) >= 73


def test_structure_aware_chunking_beats_fixed_chunks():
    struct = correct_rate(load("docs_struct_cs1000_ov100_k4_rerank.jsonl"))
    fixed = correct_rate(load("docs_fixed_cs500_ov50_k4_rerank.jsonl"))
    assert struct - fixed >= 0.15
