#!/usr/bin/env python3
"""
Evaluation and Selection Measurement Script for AIClipAgent Pro.
Stage A - Read-Only Measurement Tool.

Measures:
1. Recall@K (matches with Gold Set with temporal intersection >= 50%)
2. MRR (Mean Reciprocal Rank)
3. Score distribution (min, max, mean, std) and score variance
4. Video timeline coverage % (continuous vs window sampling)
"""

import sys
import json
import math
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.core.selector import select_candidates


def compute_overlap(cand_start, cand_end, gold_start, gold_end):
    """Calculate temporal intersection over gold duration."""
    inter = max(0.0, min(cand_end, gold_end) - max(cand_start, gold_start))
    gold_dur = max(0.1, gold_end - gold_start)
    return inter / gold_dur


def compute_candidate_coverage(candidates, duration):
    """Compute exact video timeline coverage of candidate intervals."""
    if not candidates or duration <= 0:
        return 0.0
    intervals = sorted([[max(0.0, float(c["start"])), min(duration, float(c["end"]))] for c in candidates])
    merged = []
    for s, e in intervals:
        if not merged or s > merged[-1][1]:
            merged.append([s, e])
        else:
            merged[-1][1] = max(merged[-1][1], e)
    covered_secs = sum(e - s for s, e in merged)
    return round((covered_secs / duration) * 100.0, 2)


def evaluate_candidates(candidates, gold_moments, ks=(3, 5, 10)):
    """Evaluate candidates against gold moments."""
    metrics = {}
    
    # Extract scores
    scores = [c.get("combined_score", c.get("text_score", 0.0)) for c in candidates]
    if scores:
        mean_score = sum(scores) / len(scores)
        variance = sum((s - mean_score) ** 2 for s in scores) / len(scores)
        std_score = math.sqrt(variance)
        metrics["score_min"] = round(min(scores), 2)
        metrics["score_max"] = round(max(scores), 2)
        metrics["score_mean"] = round(mean_score, 2)
        metrics["score_std"] = round(std_score, 3)
    else:
        metrics["score_min"] = 0.0
        metrics["score_max"] = 0.0
        metrics["score_mean"] = 0.0
        metrics["score_std"] = 0.0

    if not gold_moments:
        for k in ks:
            metrics[f"recall@{k}"] = None
        metrics["mrr"] = None
        return metrics

    # Recall@K and MRR computation
    recalls = {}
    for k in ks:
        top_k = candidates[:k]
        matched_gold = 0
        for gold in gold_moments:
            g_start = float(gold["start"])
            g_end = float(gold["end"])
            is_matched = any(
                compute_overlap(c["start"], c["end"], g_start, g_end) >= 0.5
                for c in top_k
            )
            if is_matched:
                matched_gold += 1
        recalls[f"recall@{k}"] = round(matched_gold / len(gold_moments), 3)

    # MRR (Mean Reciprocal Rank)
    reciprocal_ranks = []
    for gold in gold_moments:
        g_start = float(gold["start"])
        g_end = float(gold["end"])
        rank = 0
        for idx, cand in enumerate(candidates, 1):
            if compute_overlap(cand["start"], cand["end"], g_start, g_end) >= 0.5:
                rank = idx
                break
        if rank > 0:
            reciprocal_ranks.append(1.0 / rank)
        else:
            reciprocal_ranks.append(0.0)

    mrr = sum(reciprocal_ranks) / len(reciprocal_ranks) if reciprocal_ranks else 0.0
    metrics.update(recalls)
    metrics["mrr"] = round(mrr, 3)

    return metrics


def main():
    transcript_path = sys.argv[1] if len(sys.argv) > 1 else str(PROJECT_ROOT / "work" / "2eb4e2988a7a" / "transcript.json")
    gold_path = sys.argv[2] if len(sys.argv) > 2 else str(PROJECT_ROOT / "eval" / "gold.json")

    print(f"[MEASURE] Reading transcript: {transcript_path}")
    if not Path(transcript_path).exists():
        print(f"[ERROR] Transcript not found: {transcript_path}")
        sys.exit(1)

    segments = json.loads(Path(transcript_path).read_text(encoding="utf-8"))
    duration = float(segments[-1]["end"])
    print(f"[MEASURE] Video Duration: {duration:.1f}s ({duration/60:.1f} mins) across {len(segments)} segments.")

    gold_moments = []
    if Path(gold_path).exists():
        gold_moments = json.loads(Path(gold_path).read_text(encoding="utf-8"))
        print(f"[MEASURE] Loaded {len(gold_moments)} Gold Set moments from {gold_path}.")
    else:
        print(f"[MEASURE NOTE] Gold Set ({gold_path}) not found or empty.")

    # Run candidates extraction (using selector)
    print("[MEASURE] Discovering candidates via select_candidates...")
    candidates = select_candidates(segments)

    coverage = compute_candidate_coverage(candidates, duration)
    print(f"[MEASURE] Timeline Coverage (from candidates): {coverage:.1f}%")

    metrics = evaluate_candidates(candidates, gold_moments)
    metrics["coverage"] = coverage
    metrics["candidate_count"] = len(candidates)

    print("\n" + "="*50)
    print("SELECTION METRICS")
    print("="*50)
    for k, v in metrics.items():
        print(f"  {k}: {v}")
    print("="*50 + "\n")

    return metrics


if __name__ == "__main__":
    main()
