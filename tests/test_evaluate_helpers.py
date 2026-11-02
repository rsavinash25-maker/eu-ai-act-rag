"""Unit tests for the evaluation helpers and the question set itself."""
import json
from pathlib import Path

import config
from evaluate import evidence_hit, is_refusal, load_questions, norm, pct

ROOT = Path(__file__).resolve().parents[1]


def test_norm_survives_pdf_spacing_and_quotes():
    assert norm("EUR 35 000\n000") == norm("eur 35000000")
    assert norm("‘deployer’") == norm("'deployer'")


def test_evidence_hit_matches_any_phrase(chunks):
    assert evidence_hit("7 % of turnover", chunks) is True
    assert evidence_hit(["not here", "social scoring"], chunks) is True
    assert evidence_hit("biometric", chunks) is False
    assert evidence_hit(None, chunks) is None


def test_is_refusal():
    assert is_refusal("I can't find that in the documents.")
    assert not is_refusal("The fine is EUR 35 000 000 [1].")


def test_pct_ignores_missing_values():
    assert pct([True, False, None]) == "50%"
    assert pct([None]) == "n/a"


def test_collection_names_are_distinct_per_config():
    assert config.collection_name(500, 50) == "docs_cs500_ov50"
    assert config.collection_name(1000, 100, "struct") == "docs_struct_cs1000_ov100"


def test_question_set_is_well_formed():
    qs = load_questions(str(ROOT / "eval" / "questions.jsonl"))
    assert len(qs) == 30
    assert len({q["id"] for q in qs}) == 30
    assert sum(1 for q in qs if q.get("answerable", True) is False) == 4
    for q in qs:
        assert q["question"].strip()
        if q.get("answerable", True):
            assert q.get("expected_answer")
