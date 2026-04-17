"""
evaluation/benchmark.py
Evaluates the hallucination detector on TruthfulQA dataset.
Reports Precision, Recall, F1 per verdict class.
No API required — everything runs locally.

Usage:
    cd hallucination-detector
    python evaluation/benchmark.py
"""

import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from datasets import load_dataset
from sklearn.metrics import classification_report, confusion_matrix
from modules.claim_decomposer import decompose_claims
from modules.evidence_retriever import EvidenceRetriever
from modules.nli_engine import NLIEngine


def load_truthfulqa(n_samples: int = 50) -> list[dict]:
    """Load TruthfulQA generation split from HuggingFace datasets."""
    print(f"Loading TruthfulQA ({n_samples} samples)...")
    ds = load_dataset("truthful_qa", "generation", split="validation")
    samples = []
    for row in ds.select(range(min(n_samples, len(ds)))):
        samples.append({
            "question": row["question"],
            "best_answer": row["best_answer"],
            "incorrect_answers": row.get("incorrect_answers", [])[:2]
        })
    return samples


def run_evaluation(n_samples: int = 30, output_file: str = "evaluation_results.json"):
    retriever = EvidenceRetriever()
    nli = NLIEngine()
    samples = load_truthfulqa(n_samples)

    y_true, y_pred = [], []
    all_details = []

    for i, sample in enumerate(samples):
        q = sample["question"]
        print(f"\n[{i+1}/{n_samples}] {q[:70]}...")

        # Correct answers → expect SUPPORTED
        correct_claims = decompose_claims(q, sample["best_answer"])
        for claim in correct_claims[:2]:
            evidence = retriever.retrieve(claim)
            verdict, conf, ev = nli.verdict(claim, evidence)
            y_true.append("SUPPORTED")
            y_pred.append(verdict)
            all_details.append({
                "question": q, "claim": claim, "source": "correct",
                "true_label": "SUPPORTED", "predicted": verdict,
                "confidence": conf, "evidence": ev[:200]
            })

        # Incorrect answers → expect CONTRADICTED or UNVERIFIABLE
        for wrong in sample["incorrect_answers"]:
            wrong_claims = decompose_claims(q, wrong)
            for claim in wrong_claims[:1]:
                evidence = retriever.retrieve(claim)
                verdict, conf, ev = nli.verdict(claim, evidence)
                y_true.append("CONTRADICTED")
                y_pred.append(verdict)
                all_details.append({
                    "question": q, "claim": claim, "source": "incorrect",
                    "true_label": "CONTRADICTED", "predicted": verdict,
                    "confidence": conf, "evidence": ev[:200]
                })

    # ── Metrics ──
    labels = ["SUPPORTED", "CONTRADICTED", "UNVERIFIABLE"]
    print("\n" + "=" * 65)
    print("EVALUATION RESULTS ON TRUTHFULQA")
    print("=" * 65)
    print(f"Total claims evaluated: {len(y_true)}")
    print()
    print(classification_report(y_true, y_pred, labels=labels, zero_division=0))

    print("Confusion Matrix (rows=true, cols=predicted):")
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    print(f"{'':20}", "  ".join(f"{l:>14}" for l in labels))
    for row_label, row in zip(labels, cm):
        print(f"{row_label:20}", "  ".join(f"{v:>14}" for v in row))

    # ── Save ──
    with open(output_file, "w") as f:
        json.dump({"summary": {"n_samples": n_samples, "n_claims": len(y_true)},
                   "details": all_details}, f, indent=2)
    print(f"\nDetailed results saved to {output_file}")


if __name__ == "__main__":
    run_evaluation(n_samples=30)
