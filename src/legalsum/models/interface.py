"""The interface every clause localiser implements (baselines now, Track A / B in Phase 4).

Offsets in a ``SpanPrediction`` are always character offsets into the ORIGINAL contract text,
end exclusive. Models may work on normalised text internally; they map back with
``NormalisedText.to_original`` before returning.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from legalsum.data.store import ContractRecord


@dataclass(frozen=True)
class SpanPrediction:
    start: int
    end: int
    score: float  # calibrated confidence in [0, 1]; used for CUAD threshold sweeps
    text: str

    def __post_init__(self) -> None:
        if not 0 <= self.start < self.end:
            raise ValueError(f"invalid span ({self.start}, {self.end})")
        if not 0.0 <= self.score <= 1.0:
            raise ValueError(f"score {self.score} outside [0, 1]")


Predictions = dict[str, list[SpanPrediction]]  # category -> ranked candidate spans


class ClauseLocalizer(Protocol):
    name: str

    def fit(self, train: list[ContractRecord], validation: list[ContractRecord]) -> None:
        """Fit on train; validation may be used for calibration / early stopping only."""

    def predict(self, contract: ContractRecord, categories: list[str]) -> Predictions:
        """Ranked candidates per category; an empty list means "no span proposed"."""


def check_predictions(contract: ContractRecord, preds: Predictions) -> None:
    """Every prediction must quote the original text exactly at its offsets."""
    for category, spans in preds.items():
        for p in spans:
            if contract.text[p.start : p.end] != p.text:
                raise ValueError(f"{contract.contract_id}/{category}: text/offset mismatch")
