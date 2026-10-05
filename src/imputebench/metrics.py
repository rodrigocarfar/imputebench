"""Métricas de erro calculadas nos valores apagados de cada coluna."""
from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

METRIC_NAMES = ("MAE", "MSE", "RMSE", "NRMSE", "R2", "MAPE", "sMAPE", "MdAPE")
HIGHER_IS_BETTER = frozenset({"R2"})


def _mape(actual: np.ndarray, pred: np.ndarray) -> float:
    valid = np.abs(actual) > 1e-8
    if not valid.any():
        return np.nan
    return float(np.mean(np.abs((actual[valid] - pred[valid]) / actual[valid])) * 100.0)


def _smape(actual: np.ndarray, pred: np.ndarray) -> float:
    denom = (np.abs(actual) + np.abs(pred)) / 2.0
    denom = np.where(denom > 1e-8, denom, 1.0)
    return float(np.mean(np.abs(actual - pred) / denom) * 100.0)


def _mdape(actual: np.ndarray, pred: np.ndarray) -> float:
    valid = np.abs(actual) > 1e-8
    if not valid.any():
        return np.nan
    return float(np.median(np.abs(actual[valid] - pred[valid]) / np.abs(actual[valid])) * 100.0)


def compute_metrics(actual, pred, scale: Optional[float] = None) -> Dict[str, float]:
    """MAE, MSE, RMSE, NRMSE (RMSE / `scale`), R², MAPE, sMAPE e MdAPE."""
    actual = np.asarray(actual, dtype=float)
    pred = np.asarray(pred, dtype=float)
    valid = np.isfinite(actual) & np.isfinite(pred)
    if not valid.any():
        return {name: np.nan for name in METRIC_NAMES}
    actual, pred = actual[valid], pred[valid]
    mse = float(mean_squared_error(actual, pred))
    rmse = math.sqrt(mse)
    return {
        "MAE": float(mean_absolute_error(actual, pred)),
        "MSE": mse,
        "RMSE": rmse,
        "NRMSE": rmse / scale if scale is not None and scale > 0 else np.nan,
        "R2": float(r2_score(actual, pred)) if len(actual) > 1 else np.nan,
        "MAPE": _mape(actual, pred),
        "sMAPE": _smape(actual, pred),
        "MdAPE": _mdape(actual, pred),
    }
