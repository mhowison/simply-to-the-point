"""Readability scoring on cleaned text.

All measures use readability-mode cleaned text.
"""

import textstat
import spacy

_nlp = None


def _get_nlp():
    """Lazy-load spaCy model."""
    global _nlp
    if _nlp is None:
        _nlp = spacy.load("en_core_web_trf")
    return _nlp


def flesch_kincaid_grade(text: str) -> float:
    """Flesch-Kincaid grade level (primary)."""
    return textstat.flesch_kincaid_grade(text)


def coleman_liau_index(text: str) -> float:
    """Coleman-Liau index (secondary)."""
    return textstat.coleman_liau_index(text)


def mean_sentence_length(text: str) -> float:
    """Mean sentence length in words (secondary)."""
    nlp = _get_nlp()
    doc = nlp(text)
    sents = list(doc.sents)
    if not sents:
        return 0.0
    lengths = [len([t for t in sent if not t.is_punct and not t.is_space]) for sent in sents]
    return sum(lengths) / len(lengths)


def ste_compliance(text: str) -> float:
    """Share of sentences within STE's 25-word limit (secondary)."""
    nlp = _get_nlp()
    doc = nlp(text)
    sents = list(doc.sents)
    if not sents:
        return 1.0
    compliant = 0
    for sent in sents:
        word_count = len([t for t in sent if not t.is_punct and not t.is_space])
        if word_count <= 25:
            compliant += 1
    return compliant / len(sents)


def passive_voice_rate(text: str) -> float:
    """Fraction of clauses with passive voice (secondary).

    Uses spaCy UD labels: nsubjpass / nsubj:pass dependency or
    Voice=Pass morphology.
    """
    nlp = _get_nlp()
    doc = nlp(text)

    total_clauses = 0
    passive_clauses = 0

    for token in doc:
        # Count finite verbs as clause indicators
        if token.pos_ in ("VERB", "AUX") and token.dep_ in ("ROOT", "conj", "advcl", "relcl", "ccomp", "xcomp"):
            total_clauses += 1
            if _is_passive_clause(token):
                passive_clauses += 1

    if total_clauses == 0:
        return 0.0
    return passive_clauses / total_clauses


def _is_passive_clause(verb_token) -> bool:
    """Check if a verb heads a passive clause."""
    # Check for nsubj:pass dependency among children
    for child in verb_token.children:
        if child.dep_ in ("nsubjpass", "nsubj:pass"):
            return True
    # Check Voice=Pass morphology on the verb itself
    if verb_token.morph.get("Voice") == ["Pass"]:
        return True
    # Check for passive auxiliary
    for child in verb_token.children:
        if child.dep_ == "auxpass" or child.dep_ == "aux:pass":
            return True
    return False


def score_all(text: str) -> dict:
    """Compute all readability measures on cleaned text."""
    return {
        "flesch_kincaid_grade": flesch_kincaid_grade(text),
        "coleman_liau_index": coleman_liau_index(text),
        "mean_sentence_length": mean_sentence_length(text),
        "ste_compliance": ste_compliance(text),
        "passive_voice_rate": passive_voice_rate(text),
    }
