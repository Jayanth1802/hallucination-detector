"""
Module 4: Hallucination Scorer
Aggregates claim-level verdicts into an answer-level hallucination score.
No external dependencies beyond Python stdlib.
"""


def compute_score(results: list[dict]) -> dict:
    """
    Compute aggregate hallucination metrics.

    Args:
        results: List of dicts — each has keys:
                 claim (str), verdict (str), confidence (float), evidence (str)

    Returns:
        Dict with hallucination_pct, risk_level, supported, contradicted,
        unverifiable, coverage, avg_confidence
    """
    total = len(results)
    if total == 0:
        return {
            "hallucination_pct": 0,
            "risk_level": "Unknown",
            "supported": 0,
            "contradicted": 0,
            "unverifiable": 0,
            "coverage": 0.0,
            "avg_confidence": 0.0
        }

    supported = sum(1 for r in results if r["verdict"] == "SUPPORTED")
    contradicted = sum(1 for r in results if r["verdict"] == "CONTRADICTED")
    unverifiable = sum(1 for r in results if r["verdict"] == "UNVERIFIABLE")

    hallucination_pct = round((contradicted / total) * 100)
    coverage = round(((supported + contradicted) / total) * 100, 1)
    avg_confidence = round(sum(r["confidence"] for r in results) / total, 2)

    if hallucination_pct == 0:
        risk_level = "Clean"
    elif hallucination_pct < 20:
        risk_level = "Low Risk"
    elif hallucination_pct < 50:
        risk_level = "Moderate Risk"
    else:
        risk_level = "High Risk"

    return {
        "hallucination_pct": hallucination_pct,
        "risk_level": risk_level,
        "supported": supported,
        "contradicted": contradicted,
        "unverifiable": unverifiable,
        "coverage": coverage,
        "avg_confidence": avg_confidence
    }


def format_report(results: list[dict], scores: dict) -> str:
    """Generate a plain-text report for logging or exporting."""
    icons = {"SUPPORTED": "[OK]", "CONTRADICTED": "[!!]", "UNVERIFIABLE": "[??]"}
    lines = [
        "=" * 60,
        "HALLUCINATION DETECTION REPORT",
        "=" * 60,
        f"Total Claims      : {len(results)}",
        f"Hallucination     : {scores['hallucination_pct']}%  ({scores['risk_level']})",
        f"Supported         : {scores['supported']}",
        f"Contradicted      : {scores['contradicted']}",
        f"Unverifiable      : {scores['unverifiable']}",
        f"Evidence Coverage : {scores['coverage']}%",
        f"Avg Confidence    : {scores['avg_confidence']}",
        "",
        "CLAIM BREAKDOWN",
        "-" * 60,
    ]
    for i, r in enumerate(results, 1):
        icon = icons.get(r["verdict"], "?")
        lines.append(f"\n[{i}] {icon} {r['verdict']}  (conf: {r['confidence']:.2f})")
        lines.append(f"    Claim    : {r['claim']}")
        lines.append(f"    Evidence : {r['evidence'][:200]}...")
    lines.append("\n" + "=" * 60)
    return "\n".join(lines)
