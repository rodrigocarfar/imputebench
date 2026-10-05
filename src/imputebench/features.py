"""Construção da matriz de preditores comum a todas as técnicas."""
from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np
import pandas as pd


def numeric_columns(df: pd.DataFrame) -> List[str]:
    return df.select_dtypes(include=[np.number]).columns.tolist()


def categorical_columns(df: pd.DataFrame, max_categories: int = 50) -> Tuple[List[str], List[str]]:
    """Separa as colunas não numéricas em (usadas, descartadas por alta cardinalidade)."""
    numeric = set(numeric_columns(df))
    candidates = [col for col in df.columns if col not in numeric]
    kept = [col for col in candidates if df[col].nunique(dropna=True) <= max_categories]
    dropped = [col for col in candidates if col not in kept]
    return kept, dropped


def feature_matrix(df: pd.DataFrame, include_categoricals: bool = True, max_categories: int = 50) -> pd.DataFrame:
    """Numéricas + one-hot das categóricas (com indicador de faltante), tudo em float."""
    numeric = df[numeric_columns(df)].astype(float)
    if not include_categoricals:
        return numeric
    kept, _ = categorical_columns(df, max_categories)
    if not kept:
        return numeric
    dummies = pd.get_dummies(df[kept].astype("object"), dummy_na=True, dtype=float)
    dummies.columns = [f"cat__{col}" for col in dummies.columns]
    dummies.index = df.index
    return pd.concat([numeric, dummies], axis=1)


def standardize_with_nan(values: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    means = np.nanmean(values, axis=0)
    scales = np.nanstd(values, axis=0)
    scales = np.where(scales > 1e-8, scales, 1.0)
    return (values - means) / scales, means, scales


def fill_back(df: pd.DataFrame, target_cols: Sequence[str], completed: np.ndarray, columns: pd.Index) -> pd.DataFrame:
    """Copia para df apenas as posições originalmente faltantes de cada coluna-alvo."""
    result = df.copy()
    for col in target_cols:
        missing = df[col].isna().to_numpy()
        if missing.any():
            result.loc[missing, col] = completed[missing, columns.get_loc(col)]
    return result
