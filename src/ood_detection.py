"""Cell-aware, training-calibrated multivariate feature OOD detector."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.covariance import LedoitWolf


@dataclass
class MahalanobisOOD:
    """Regularised Mahalanobis detector calibrated on disjoint cells.

    Inputs must already use the source training fold's imputation/scaling.
    Calibration threshold is empirical; it is not a probability of failure.
    """

    center: np.ndarray
    precision: np.ndarray
    threshold: float
    calibration_quantile: float
    calibration_count: int

    @classmethod
    def fit(cls, train_x: np.ndarray, calibration_x: np.ndarray,
            quantile: float = .95) -> "MahalanobisOOD":
        train_x = np.asarray(train_x, dtype=float)
        calibration_x = np.asarray(calibration_x, dtype=float)
        if train_x.ndim != 2 or calibration_x.ndim != 2 or train_x.shape[1] != calibration_x.shape[1]:
            raise ValueError("train and calibration matrices must be 2-D with matching columns")
        if not np.isfinite(train_x).all() or not np.isfinite(calibration_x).all():
            raise ValueError("OOD inputs must be finite after training-fold preprocessing")
        if len(train_x) < 3 or len(calibration_x) < 1 or not 0 < quantile < 1:
            raise ValueError("insufficient rows or invalid calibration quantile")
        estimator = LedoitWolf().fit(train_x)
        center = estimator.location_
        precision = estimator.precision_
        scores = cls._distance(calibration_x, center, precision)
        # Conservative finite-sample upper order statistic. If the requested
        # quantile lies above the observed calibration support, use its maximum.
        rank = min(len(scores) - 1, int(np.ceil((len(scores) + 1) * quantile)) - 1)
        threshold = float(np.sort(scores)[max(0, rank)])
        return cls(center=center, precision=precision, threshold=threshold,
                   calibration_quantile=float(quantile), calibration_count=len(scores))

    @staticmethod
    def _distance(x: np.ndarray, center: np.ndarray, precision: np.ndarray) -> np.ndarray:
        delta = np.asarray(x, dtype=float) - center
        return np.sqrt(np.maximum(np.einsum("bi,ij,bj->b", delta, precision, delta), 0.0))

    def score(self, x: np.ndarray) -> np.ndarray:
        return self._distance(x, self.center, self.precision)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.score(x) > self.threshold
