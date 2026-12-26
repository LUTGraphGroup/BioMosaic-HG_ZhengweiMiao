"""Validation-selected checkpoint weight averaging utilities."""

import math

import torch


def _score_weights(records, temperature):
    if temperature <= 0.0:
        return [1.0 / len(records)] * len(records)
    scores = [float(record["score"]) for record in records]
    maximum = max(scores)
    unnormalized = [
        math.exp((score - maximum) / temperature) for score in scores]
    denominator = sum(unnormalized)
    return [value / denominator for value in unnormalized]


def save_weight_averaged_checkpoint(records, output_path,
                                    temperature=0.01):
    """Average top validation-selected state dictionaries on CPU."""

    if not records:
        raise ValueError("records cannot be empty")
    weights = _score_weights(records, float(temperature))
    averaged = None
    reference = None
    for record, weight in zip(records, weights):
        state = torch.load(record["path"], map_location="cpu")
        if reference is None:
            reference = state
            averaged = {}
            for key, value in state.items():
                averaged[key] = (
                    value.detach().to(dtype=torch.float64).mul(weight)
                    if torch.is_floating_point(value)
                    else value.detach().clone())
            continue
        if state.keys() != reference.keys():
            raise RuntimeError(
                "Checkpoint state dictionaries do not have identical keys")
        for key, value in state.items():
            if torch.is_floating_point(value):
                averaged[key].add_(
                    value.detach().to(dtype=torch.float64), alpha=weight)

    for key, value in reference.items():
        if torch.is_floating_point(value):
            averaged[key] = averaged[key].to(dtype=value.dtype)
    torch.save(averaged, output_path)
    return {
        "checkpoint": output_path,
        "source_epochs": [int(record["epoch"]) for record in records],
        "source_scores": [float(record["score"]) for record in records],
        "weights": [float(value) for value in weights],
        "temperature": float(temperature),
    }
