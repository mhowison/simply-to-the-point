"""Tests for readability scoring module.

Note: spaCy model must be installed to run these tests.
Run: python -m spacy download en_core_web_trf
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

try:
    import spacy
    spacy.load("en_core_web_trf")
    HAS_SPACY_MODEL = True
except (ImportError, OSError):
    HAS_SPACY_MODEL = False

from src.readability import flesch_kincaid_grade, coleman_liau_index

needs_spacy = pytest.mark.skipif(not HAS_SPACY_MODEL, reason="spaCy model not installed")


def test_fk_grade_simple_text():
    """Simple text should have a low FK grade."""
    text = "The cat sat on the mat. The dog ran in the yard. It was a good day."
    grade = flesch_kincaid_grade(text)
    assert grade < 5, f"Simple text FK grade too high: {grade}"


def test_fk_grade_complex_text():
    """Complex text should have a higher FK grade."""
    text = (
        "The epistemological implications of quantum mechanical phenomena "
        "necessitate a comprehensive reevaluation of our foundational "
        "philosophical assumptions regarding the nature of observable reality "
        "and the methodological frameworks employed in empirical investigation."
    )
    grade = flesch_kincaid_grade(text)
    assert grade > 10, f"Complex text FK grade too low: {grade}"


def test_coleman_liau_simple():
    text = "The cat sat on the mat. The dog ran fast."
    cli = coleman_liau_index(text)
    assert cli < 5, f"Simple text CLI too high: {cli}"


@needs_spacy
def test_mean_sentence_length():
    from src.readability import mean_sentence_length
    text = "Short. Also short. Very short too."
    msl = mean_sentence_length(text)
    assert 1 <= msl <= 4, f"Mean sentence length unexpected: {msl}"


@needs_spacy
def test_ste_compliance():
    from src.readability import ste_compliance
    # All short sentences
    text = "Do this step. Then do that. Check the result."
    compliance = ste_compliance(text)
    assert compliance == 1.0, f"All-short text should be 100% compliant: {compliance}"


@needs_spacy
def test_ste_compliance_mixed():
    from src.readability import ste_compliance
    short = "Do this."
    long = "This is a very long sentence with many words that goes on and on and on and on and on and on and on until it exceeds the twenty five word limit quite significantly."
    text = f"{short} {long}"
    compliance = ste_compliance(text)
    assert 0 < compliance < 1, f"Mixed text should be partial compliance: {compliance}"


@needs_spacy
def test_passive_voice_active():
    from src.readability import passive_voice_rate
    text = "The team completed the project. They delivered the results on time."
    rate = passive_voice_rate(text)
    assert rate < 0.3, f"Active text passive rate too high: {rate}"


@needs_spacy
def test_passive_voice_passive():
    from src.readability import passive_voice_rate
    text = "The project was completed by the team. The results were delivered on time."
    rate = passive_voice_rate(text)
    assert rate > 0.3, f"Passive text passive rate too low: {rate}"
