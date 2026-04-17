"""
Module 1: Claim Decomposer (100% Local - No API)
Uses spaCy + heuristic rules to extract atomic factual claims
from an LLM answer. No external API calls required.
"""

import re
import spacy
from spacy.cli import download as spacy_download


def load_nlp():
    """Load spaCy model, downloading if not present."""
    try:
        return spacy.load("en_core_web_sm")
    except OSError:
        print("Downloading spaCy model en_core_web_sm...")
        spacy_download("en_core_web_sm")
        return spacy.load("en_core_web_sm")


# Patterns that indicate a claim is factual (not opinion/filler)
FACTUAL_PATTERNS = [
    r"\b(is|was|were|are|has|have|had|did|does|do)\b",
    r"\b(born|died|founded|created|invented|discovered|developed|released|published)\b",
    r"\b(in \d{4}|on [A-Z][a-z]+ \d+|at age \d+)\b",
    r"\b(won|received|awarded|named|called|known as)\b",
    r"\b(located|based|headquartered|situated)\b",
]

# Patterns to discard (opinions, meta-statements, vague sentences)
DISCARD_PATTERNS = [
    r"^(however|therefore|thus|hence|so|but|and|or|also)\b",
    r"\b(i think|i believe|arguably|perhaps|maybe|might|could)\b",
    r"\b(famous for|well[- ]known|considered one of|regarded as)\b",
    r"^(this|these|that|those|it) (is|was|are|were) (a|an|the)?\s*(very|quite|extremely)?\s*\w+\.$",
]

COMPILED_FACTUAL = [re.compile(p, re.IGNORECASE) for p in FACTUAL_PATTERNS]
COMPILED_DISCARD = [re.compile(p, re.IGNORECASE) for p in DISCARD_PATTERNS]


def is_factual(sentence: str) -> bool:
    """Return True if sentence looks like a verifiable factual claim."""
    s = sentence.strip()
    if len(s.split()) < 5 or len(s.split()) > 60:
        return False
    for pat in COMPILED_DISCARD:
        if pat.search(s):
            return False
    for pat in COMPILED_FACTUAL:
        if pat.search(s):
            return True
    return False


def split_compound_sentence(sentence: str, nlp) -> list[str]:
    """
    Split compound sentences joined by 'and', 'but', 'while' etc.
    into simpler atomic claims where subject can be inferred.
    e.g. 'He won X and also received Y' → ['He won X', 'He also received Y']
    """
    doc = nlp(sentence)
    # Find root verb and subject
    root = None
    subject = None
    for token in doc:
        if token.dep_ == "ROOT":
            root = token
        if token.dep_ in ("nsubj", "nsubjpass") and token.head.dep_ == "ROOT":
            subject = token

    # Split on coordinating conjunctions at clause level
    splits = []
    current = []
    for token in doc:
        if token.dep_ == "cc" and token.head == root:
            if current:
                splits.append(" ".join(t.text for t in current).strip())
                current = []
                # Re-inject subject for continuity
                if subject:
                    current.append(subject)
        else:
            current.append(token)
    if current:
        splits.append(" ".join(t.text for t in current).strip())

    # If split failed or produced duplicates, return original
    if len(splits) <= 1:
        return [sentence]
    return [s for s in splits if len(s.split()) >= 4]


def decompose_claims(question: str, answer: str) -> list[str]:
    """
    Decompose an LLM answer into atomic factual claims.
    100% local — uses spaCy for sentence segmentation.

    Args:
        question: The original question asked (used for context)
        answer: The LLM answer to decompose

    Returns:
        List of atomic claim strings
    """
    nlp = load_nlp()
    doc = nlp(answer)

    raw_sentences = [sent.text.strip() for sent in doc.sents]

    claims = []
    for sent in raw_sentences:
        # Try splitting compound sentences first
        sub_sents = split_compound_sentence(sent, nlp)
        for s in sub_sents:
            cleaned = s.strip().rstrip(",;")
            if is_factual(cleaned):
                claims.append(cleaned)

    # Fallback: if no claims extracted, use all sentences with min length
    if not claims:
        claims = [
            s.strip() for s in raw_sentences
            if len(s.strip().split()) >= 6
        ]

    # Deduplicate
    seen = set()
    unique = []
    for c in claims:
        key = c.lower().strip(".")
        if key not in seen:
            seen.add(key)
            unique.append(c)

    return unique


if __name__ == "__main__":
    q = "Tell me about Albert Einstein"
    a = ("Albert Einstein was born on March 14, 1879, in Ulm, Germany. "
         "He developed the theory of relativity and won the Nobel Prize in Physics in 1921. "
         "He emigrated to the United States in 1933. "
         "He also invented the atomic bomb.")
    claims = decompose_claims(q, a)
    print(f"Extracted {len(claims)} claims:")
    for i, c in enumerate(claims, 1):
        print(f"  {i}. {c}")
