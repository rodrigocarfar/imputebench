"""Simulação de valores faltantes sob MCAR, MAR e MNAR com taxa calibrada."""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import brentq
from scipy.special import expit

from .features import numeric_columns

MECHANISMS = ("MCAR", "MAR", "MNAR")


def standardized_ranks(values) -> np.ndarray:
    ranks = stats.rankdata(np.asarray(values, dtype=float), method="average")
    return (ranks - ranks.mean()) / (ranks.std() + 1e-12)


def calibrated_logistic_mask(z: np.ndarray, rate: float, strength: float, rng: np.random.Generator) -> np.ndarray:
    """P(ausente) = expit(b + strength * z), com o intercepto b ajustado para que a média seja `rate`."""
    intercept = brentq(lambda b: expit(b + strength * z).mean() - rate, -50.0, 50.0)
    return rng.random(len(z)) < expit(intercept + strength * z)


def choose_mar_surrogate(df: pd.DataFrame, target_cols: Sequence[str]) -> Optional[str]:
    """Escolhe, entre as numéricas completas fora dos alvos, a mais associada aos alvos (|Spearman| médio)."""
    candidates = [
        col for col in numeric_columns(df)
        if col not in target_cols and df[col].notna().all() and df[col].nunique() > 1
    ]
    if not candidates:
        return None
    corr = df[candidates + list(target_cols)].corr(method="spearman").fillna(0.0)
    return str(corr.loc[candidates, list(target_cols)].abs().mean(axis=1).idxmax())


def simulate_missingness(
    df: pd.DataFrame,
    target_cols: Sequence[str],
    missing_rate: float,
    mechanism: str,
    seed: int = 42,
    surrogate: Optional[str] = None,
    strength: float = 2.0,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """Apaga valores das colunas-alvo e devolve (df mascarado, máscaras dos valores apagados).

    - MCAR: probabilidade constante.
    - MAR: depende de `surrogate`, uma numérica completa fora dos alvos (escolhida automaticamente se None).
    - MNAR: depende do próprio valor (valores maiores somem mais).

    Em MAR e MNAR a probabilidade é logística nos postos padronizados e calibrada para a taxa pedida.
    """
    target_cols = list(target_cols)
    if not 0 < missing_rate < 1:
        raise ValueError("missing_rate deve estar entre 0 e 1 (ex.: 0.1 para 10%).")
    if mechanism not in MECHANISMS:
        raise ValueError(f"mechanism deve ser um de {MECHANISMS}.")
    if len(df) < 2:
        raise ValueError("df precisa de pelo menos duas linhas.")
    if df[target_cols].isna().any().any():
        raise ValueError("As colunas-alvo precisam estar completas na base de referência.")

    rng = np.random.default_rng(seed)
    masked = df.copy()
    masks: Dict[str, np.ndarray] = {}

    if mechanism == "MAR":
        surrogate = surrogate or choose_mar_surrogate(df, target_cols)
        if surrogate is None:
            raise ValueError("MAR precisa de uma coluna numérica completa fora dos alvos.")
        if surrogate in target_cols:
            raise ValueError(f"A variável substituta do MAR ({surrogate!r}) não pode ser um alvo.")
        if df[surrogate].isna().any():
            raise ValueError(f"A variável substituta do MAR ({surrogate!r}) precisa estar completa.")
        surrogate_z = standardized_ranks(df[surrogate])

    for col in target_cols:
        if mechanism == "MCAR":
            mask = rng.random(len(df)) < missing_rate
        elif mechanism == "MAR":
            mask = calibrated_logistic_mask(surrogate_z, missing_rate, strength, rng)
        else:
            mask = calibrated_logistic_mask(standardized_ranks(df[col]), missing_rate, strength, rng)
        if not mask.any():
            mask[rng.integers(len(df))] = True
        if mask.all():
            mask[rng.integers(len(df))] = False
        masked[col] = masked[col].astype(float)
        masked.loc[mask, col] = np.nan
        masks[col] = mask
    return masked, masks
