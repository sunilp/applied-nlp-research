"""Span-level evaluation metrics for NER.

Standard NER evaluation uses span-level metrics:
- A prediction is correct only if both the entity type AND
  the exact span boundaries match the gold annotation.
"""

from typing import Dict, List, Tuple


def extract_spans(tags: List[str]) -> List[Tuple[str, int, int]]:
    """Extract entity spans from BIO tag sequence.

    Returns list of (entity_type, start_idx, end_idx) tuples.
    """
    spans = []
    current_type = None
    current_start = None

    for i, tag in enumerate(tags):
        if tag.startswith("B-"):
            if current_type is not None:
                spans.append((current_type, current_start, i))
            current_type = tag[2:]
            current_start = i
        elif tag.startswith("I-"):
            if current_type is None or tag[2:] != current_type:
                if current_type is not None:
                    spans.append((current_type, current_start, i))
                current_type = tag[2:]
                current_start = i
        else:
            if current_type is not None:
                spans.append((current_type, current_start, i))
                current_type = None

    if current_type is not None:
        spans.append((current_type, current_start, len(tags)))

    return spans


def span_f1(
    predictions: List[List[str]],
    gold: List[List[str]],
) -> Dict[str, Dict[str, float]]:
    """Compute span-level precision, recall, F1 per entity type."""
    pred_spans_all = [extract_spans(p) for p in predictions]
    gold_spans_all = [extract_spans(g) for g in gold]

    type_tp: Dict[str, int] = {}
    type_fp: Dict[str, int] = {}
    type_fn: Dict[str, int] = {}

    for pred_spans, gold_spans in zip(pred_spans_all, gold_spans_all):
        pred_set = set(pred_spans)
        gold_set = set(gold_spans)

        for span in pred_set:
            entity_type = span[0]
            if span in gold_set:
                type_tp[entity_type] = type_tp.get(entity_type, 0) + 1
            else:
                type_fp[entity_type] = type_fp.get(entity_type, 0) + 1

        for span in gold_set:
            entity_type = span[0]
            if span not in pred_set:
                type_fn[entity_type] = type_fn.get(entity_type, 0) + 1

    all_types = set(type_tp) | set(type_fp) | set(type_fn)
    results: Dict[str, Dict[str, float]] = {}

    total_tp = total_fp = total_fn = 0

    for entity_type in sorted(all_types):
        tp = type_tp.get(entity_type, 0)
        fp = type_fp.get(entity_type, 0)
        fn = type_fn.get(entity_type, 0)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        results[entity_type] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": tp + fn,
        }

        total_tp += tp
        total_fp += fp
        total_fn += fn

    # Micro-average
    micro_p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    micro_r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r) if (micro_p + micro_r) > 0 else 0.0
    results["micro_avg"] = {"precision": micro_p, "recall": micro_r, "f1": micro_f1, "support": total_tp + total_fn}

    return results
