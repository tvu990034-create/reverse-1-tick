from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True, slots=True)
class FitDiagnostics:
    model: str
    training_rows: int
    training_classes: tuple[int, ...]
    training_cutoff_ns: int
    fallback_prediction: int
    fit_error: str | None = None


class TickDirectionalEngine:
    """Small causal 3-class baseline for UP/DOWN/FLAT next-trade targets."""

    def __init__(self, min_training_rows: int = 100, random_seed: int = 20261212):
        if min_training_rows < 1:
            raise ValueError("min_training_rows must be positive")
        self.min_training_rows = int(min_training_rows)
        self.random_seed = int(random_seed)

    @staticmethod
    def _majority(y: np.ndarray) -> int:
        labels, counts = np.unique(y.astype(np.int8), return_counts=True)
        return int(labels[np.argmax(counts)]) if len(labels) else 0

    def fit_predict(
        self,
        train_x: np.ndarray,
        train_y: np.ndarray,
        test_x: np.ndarray,
        *,
        training_cutoff_ns: int,
    ) -> tuple[np.ndarray, FitDiagnostics]:
        train_x = np.asarray(train_x, dtype=np.float32)
        train_y = np.asarray(train_y, dtype=np.int8).reshape(-1)
        test_x = np.asarray(test_x, dtype=np.float32)
        if train_x.ndim != 2 or test_x.ndim != 2 or train_x.shape[1] != test_x.shape[1]:
            raise ValueError("training and test feature matrices must be 2-D with matching columns")
        if len(train_x) != len(train_y):
            raise ValueError("training features and labels must have equal lengths")
        if not np.isin(train_y, (-1, 0, 1)).all():
            raise ValueError("training target labels must be -1, 0, or +1")
        if not np.isfinite(train_x).all() or not np.isfinite(test_x).all():
            raise ValueError("feature matrices must be finite")

        classes = tuple(int(value) for value in np.unique(train_y))
        fallback = self._majority(train_y)
        if len(train_y) == 0:
            fallback, model_name = 0, "cold_start_flat"
        elif len(train_y) < self.min_training_rows or len(classes) < 2:
            model_name = "training_majority_fallback"
        else:
            model_name = "tick_logistic_regression"

        if model_name != "tick_logistic_regression":
            prediction = np.full(len(test_x), fallback, dtype=np.int8)
            return prediction, FitDiagnostics(
                model_name, len(train_y), classes, int(training_cutoff_ns), fallback
            )

        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=0.25, max_iter=1000, solver="lbfgs", random_state=self.random_seed,
            ),
        )
        try:
            model.fit(train_x, train_y)
            prediction = model.predict(test_x).astype(np.int8, copy=False)
            if not np.isin(prediction, (-1, 0, 1)).all():
                raise RuntimeError("classifier emitted a label outside {-1, 0, 1}")
            diagnostics = FitDiagnostics(
                model_name, len(train_y), classes, int(training_cutoff_ns), fallback
            )
            return prediction, diagnostics
        except (ValueError, FloatingPointError, RuntimeError) as exc:
            prediction = np.full(len(test_x), fallback, dtype=np.int8)
            diagnostics = FitDiagnostics(
                "fit_error_majority_fallback", len(train_y), classes,
                int(training_cutoff_ns), fallback, fit_error=type(exc).__name__,
            )
            return prediction, diagnostics
