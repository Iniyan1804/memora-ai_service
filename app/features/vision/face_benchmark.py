"""Offline threshold evaluation utilities for face clustering precision & recall."""

from collections import Counter
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LabeledFaceSample:
    """Single labeled face embedding used to evaluate clustering thresholds."""

    person_label: str
    embedding: list[float]
    quality_score: float = 1.0


@dataclass(frozen=True)
class ThresholdMetrics:
    """Pairwise precision, recall, F1, false merges, and purity for one threshold."""

    threshold: float
    cluster_count: int
    pairwise_precision: float
    pairwise_recall: float
    pairwise_f1: float
    false_merges: int
    cluster_purity: float


def _normalize(vec: list[float]) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    return arr / norm if norm > 1e-12 else arr


def cluster_quality_weighted(
    samples: list[LabeledFaceSample],
    threshold: float,
    min_centroid_quality: float = 0.35,
) -> list[list[int]]:
    """Cluster samples sequentially using quality-weighted normalized centroids."""
    clusters: list[list[int]] = []
    centroids: list[np.ndarray] = []

    ordered = sorted(range(len(samples)), key=lambda idx: samples[idx].quality_score, reverse=True)
    for idx in ordered:
        emb = _normalize(samples[idx].embedding)
        best_c = -1
        best_sim = threshold
        for c_idx, centroid in enumerate(centroids):
            sim = float(np.dot(emb, centroid))
            if sim >= threshold and sim >= best_sim:
                best_sim = sim
                best_c = c_idx

        if best_c < 0:
            clusters.append([idx])
            centroids.append(emb)
        else:
            clusters[best_c].append(idx)
            eligible = [
                i for i in clusters[best_c] if samples[i].quality_score >= min_centroid_quality
            ] or clusters[best_c]
            weighted = np.zeros_like(emb)
            for i in eligible:
                weight = max(0.15, float(samples[i].quality_score))
                weighted += weight * _normalize(samples[i].embedding)
            norm = float(np.linalg.norm(weighted))
            centroids[best_c] = weighted / norm if norm > 1e-12 else centroids[best_c]

    return clusters


def evaluate_clustering_thresholds(
    samples: list[LabeledFaceSample],
    thresholds: list[float] | None = None,
) -> list[ThresholdMetrics]:
    """Sweep similarity thresholds and compute clustering precision, recall, F1, and purity."""
    if not samples:
        return []
    sweep = thresholds or [0.40, 0.45, 0.50, 0.55, 0.60]
    metrics: list[ThresholdMetrics] = []

    n = len(samples)
    true_same_total = sum(
        1
        for i in range(n)
        for j in range(i + 1, n)
        if samples[i].person_label == samples[j].person_label
    )

    for thresh in sweep:
        clusters = cluster_quality_weighted(samples, threshold=thresh)
        cluster_of: dict[int, int] = {}
        for cid, members in enumerate(clusters):
            for idx in members:
                cluster_of[idx] = cid

        tp = 0
        fp = 0
        for i in range(n):
            for j in range(i + 1, n):
                if cluster_of[i] == cluster_of[j]:
                    if samples[i].person_label == samples[j].person_label:
                        tp += 1
                    else:
                        fp += 1

        precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
        recall = tp / true_same_total if true_same_total > 0 else 1.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        majority_sum = sum(
            Counter(samples[i].person_label for i in members).most_common(1)[0][1]
            for members in clusters
        )
        purity = majority_sum / n

        metrics.append(
            ThresholdMetrics(
                threshold=round(thresh, 2),
                cluster_count=len(clusters),
                pairwise_precision=round(precision, 4),
                pairwise_recall=round(recall, 4),
                pairwise_f1=round(f1, 4),
                false_merges=fp,
                cluster_purity=round(purity, 4),
            )
        )

    return metrics
