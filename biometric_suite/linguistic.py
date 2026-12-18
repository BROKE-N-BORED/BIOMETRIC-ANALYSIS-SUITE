"""Language / Statement lead: per-segment linguistic markers from the
transcript — hedging, pronouns, negation, tense, disfluencies. Pure text
measurement; with no transcript every marker is None (not measurable)."""
from __future__ import annotations

import re

HEDGES = {"maybe", "perhaps", "probably", "possibly", "sort", "kind",
          "somewhat", "guess", "think", "believe", "suppose", "actually",
          "basically", "literally", "just", "really", "very"}
FIRST_PERSON = {"i", "me", "my", "mine", "myself", "we", "us", "our"}
THIRD_PERSON = {"he", "she", "they", "him", "her", "them", "his", "hers"}
NEGATIONS = {"not", "no", "never", "n't", "cannot", "can't", "won't",
             "don't", "didn't", "doesn't", "isn't", "wasn't", "aren't"}
DISFLUENT = {"uh", "um", "erm", "uhh", "umm"}
PAST_MARKERS = {"was", "were", "had", "did", "went", "said", "told"}
PRESENT_MARKERS = {"is", "are", "am", "do", "does", "go", "say", "tell"}


def analyze_text(text: str) -> dict:
    words = re.findall(r"[a-z']+", (text or "").lower())
    n = len(words)
    if n == 0:
        return {"words": 0, "hedge_rate": None, "first_person_rate": None,
                "third_person_rate": None, "negation_rate": None,
                "disfluency_count": None, "past_ratio": None,
                "detail_density": None, "verifiable_details": None,
                "numbers_count": None, "named_refs_count": None}
    cnt = lambda vocab: sum(1 for w in words
                            if w in vocab or (vocab is NEGATIONS and
                                              w.endswith("n't")))
    past, pres = cnt(PAST_MARKERS), cnt(PRESENT_MARKERS)
    content = [w for w in words if w not in HEDGES and w not in FIRST_PERSON
               and w not in THIRD_PERSON and len(w) > 2]
    tokens = re.findall(r"[A-Za-z']+|\d+(?:[.,]\d+)?", text or "")
    numbers = sum(1 for tok in tokens if any(ch.isdigit() for ch in tok))
    proper = sum(1 for tok in tokens[1:] if tok[:1].isupper())
    return {
        "words": n,
        "hedge_rate": round(cnt(HEDGES) / n, 3),
        "first_person_rate": round(cnt(FIRST_PERSON) / n, 3),
        "third_person_rate": round(cnt(THIRD_PERSON) / n, 3),
        "negation_rate": round(cnt(NEGATIONS) / n, 3),
        "disfluency_count": cnt(DISFLUENT),
        "past_ratio": round(past / (past + pres), 3) if (past + pres) else None,
        # Detail density + verifiable details: the strongest research
        # categories (DePaulo d=-0.30 for fewer details; Verifiability
        # Approach). Reported as counts/rates only — never a score.
        "detail_density": round(len(set(content)) / n, 3),
        "verifiable_details": numbers + proper,
        "numbers_count": numbers,
        "named_refs_count": proper,
    }
