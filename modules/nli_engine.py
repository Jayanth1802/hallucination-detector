"""
Module 3: NLI Verdict Engine (100% Local - No API)
Uses cross-encoder/nli-deberta-v3-base from HuggingFace,
downloaded once and cached locally (~180MB).
Runs entirely on CPU. No API keys needed.

Verdict mapping:
  ENTAILMENT    → SUPPORTED       (evidence confirms the claim)
  CONTRADICTION → CONTRADICTED    (evidence refutes the claim)
  NEUTRAL       → UNVERIFIABLE    (evidence unrelated / insufficient)
"""

import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import torch.nn.functional as F

NLI_MODEL = "cross-encoder/nli-deberta-v3-base"

# DeBERTa NLI label order from model config
LABEL_ORDER = ["contradiction", "entailment", "neutral"]

VERDICT_MAP = {
    "entailment": "SUPPORTED",
    "contradiction": "CONTRADICTED",
    "neutral": "UNVERIFIABLE"
}


class NLIEngine:
    def __init__(self):
        print(f"Loading NLI model: {NLI_MODEL}")
        print("(Downloads ~180MB on first run, cached after that)")
        self.tokenizer = AutoTokenizer.from_pretrained(NLI_MODEL)
        self.model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL)
        self.model.eval()
        print("NLI model ready.")

    def _classify_pair(self, claim: str, evidence: str) -> dict:
        """
        Run NLI on a single (premise=evidence, hypothesis=claim) pair.

        Returns:
            dict with keys: label (str), confidence (float), all_scores (dict)
        """
        # Truncate to model max length (512 tokens)
        inputs = self.tokenizer(
            evidence[:1000],
            claim,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True
        )

        with torch.no_grad():
            logits = self.model(**inputs).logits

        probs = F.softmax(logits, dim=-1).squeeze().tolist()

        # Map probabilities to labels
        score_dict = {label: float(prob) for label, prob in zip(LABEL_ORDER, probs)}

        best_label = max(score_dict, key=score_dict.get)

        return {
            "label": VERDICT_MAP[best_label],
            "confidence": score_dict[best_label],
            "all_scores": {VERDICT_MAP[k]: v for k, v in score_dict.items()}
        }

    def verdict(self, claim: str, evidence_chunks: list[str]) -> tuple[str, float, str]:
        """
        Verdict a claim against multiple evidence chunks.
        Uses conservative majority vote:
        - If ANY chunk contradicts → mark CONTRADICTED
        - Otherwise take majority label

        Args:
            claim: Atomic factual claim to verify
            evidence_chunks: List of retrieved evidence passages

        Returns:
            Tuple of (verdict_label, confidence, best_evidence_text)
        """
        if not evidence_chunks or "No relevant evidence" in evidence_chunks[0]:
            return "UNVERIFIABLE", 0.5, "No relevant evidence found in knowledge base."

        results = []
        for chunk in evidence_chunks:
            r = self._classify_pair(claim, chunk)
            results.append({
                "label": r["label"],
                "confidence": r["confidence"],
                "evidence": chunk
            })

        # Conservative strategy: any contradiction wins
        contradictions = [r for r in results if r["label"] == "CONTRADICTED"]
        if contradictions:
            best = max(contradictions, key=lambda x: x["confidence"])
            avg_conf = float(np.mean([r["confidence"] for r in contradictions]))
            return "CONTRADICTED", avg_conf, best["evidence"]

        # Otherwise majority vote
        label_groups = {}
        for r in results:
            label_groups.setdefault(r["label"], []).append(r)

        winner_label = max(label_groups, key=lambda k: len(label_groups[k]))
        winner_group = label_groups[winner_label]
        avg_conf = float(np.mean([r["confidence"] for r in winner_group]))
        best = max(winner_group, key=lambda x: x["confidence"])

        return winner_label, avg_conf, best["evidence"]

    def batch_verdict(self, claims_with_evidence: list[dict]) -> list[dict]:
        """
        Process multiple claims at once.
        Each item: {"claim": str, "evidence_chunks": list[str]}
        Returns list of {"claim", "verdict", "confidence", "evidence"}
        """
        output = []
        for item in claims_with_evidence:
            v, c, e = self.verdict(item["claim"], item["evidence_chunks"])
            output.append({
                "claim": item["claim"],
                "verdict": v,
                "confidence": c,
                "evidence": e
            })
        return output


if __name__ == "__main__":
    engine = NLIEngine()

    tests = [
        {
            "claim": "Albert Einstein was born in 1879",
            "evidence": "Albert Einstein (14 March 1879 – 18 April 1955) was a German-born theoretical physicist, widely held to be one of the greatest and most influential scientists of all time."
        },
        {
            "claim": "Albert Einstein invented the atomic bomb",
            "evidence": "The Manhattan Project was a research and development program during World War II. J. Robert Oppenheimer was the scientific director. Einstein was not directly involved."
        },
        {
            "claim": "Python was created in 1800",
            "evidence": "Python is a high-level, general-purpose programming language. Its design philosophy emphasizes code readability. Guido van Rossum began working on Python in the late 1980s as a successor to ABC and first released it in 1991."
        }
    ]

    for t in tests:
        verdict, conf, ev = engine.verdict(t["claim"], [t["evidence"]])
        print(f"\nClaim    : {t['claim']}")
        print(f"Verdict  : {verdict} (confidence: {conf:.2%})")
        print(f"Evidence : {ev[:120]}...")
