"""PICA: Parameter-based Imputation via Cycle-ensemble Averaging.

Referências:
- Vo et al., "PICA: Interpretable imputation for randomly missing data", Information Sciences 749 (2026).
- Nguyen et al., "DPER: Direct parameter estimation for randomly missing data", Knowledge-Based Systems 240 (2022).

Implementação própria, feita a partir da descrição publicada (não há código oficial dos autores).
O tamanho das janelas e a ordem das variáveis no ciclo (a ordem das colunas) são escolhas desta
implementação. Com window_fraction=1.0 o método se reduz ao DPEI puro.
"""
from __future__ import annotations

import math
from typing import Sequence, Tuple

import numpy as np
import pandas as pd

from .features import fill_back, standardize_with_nan


def dper_pair_covariance(a: np.ndarray, b: np.ndarray, var_a: float, var_b: float) -> float:
    """Covariância de um par pela máxima verossimilhança (médias e variâncias fixas).

    Derivando o log da verossimilhança das linhas em que o par está completo em relação a s:
        -m s^3 + S_ab s^2 + (m v_a v_b - v_b S_aa - v_a S_bb) s + S_ab v_a v_b = 0,
    com a e b já centrados e S_xy = sum(x * y).
    """
    m = len(a)
    s_aa, s_bb, s_ab = float(a @ a), float(b @ b), float(a @ b)
    roots = np.roots([-m, s_ab, m * var_a * var_b - var_b * s_aa - var_a * s_bb, s_ab * var_a * var_b])
    bound = math.sqrt(var_a * var_b)
    candidates = [r.real for r in roots if abs(r.imag) < 1e-8 and abs(r.real) < bound]
    if not candidates:
        return float(np.clip(s_ab / m, -0.99 * bound, 0.99 * bound))

    def log_likelihood(sigma: float) -> float:
        det = var_a * var_b - sigma ** 2
        return -0.5 * m * math.log(det) - (var_b * s_aa - 2 * sigma * s_ab + var_a * s_bb) / (2 * det)

    return float(max(candidates, key=log_likelihood))


def nearest_psd(cov: np.ndarray, floor: float = 1e-8) -> np.ndarray:
    values, vectors = np.linalg.eigh((cov + cov.T) / 2)
    return (vectors * np.clip(values, floor, None)) @ vectors.T


def dper_estimate(Z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Vetor de médias e matriz de covariância estimados diretamente dos dados incompletos."""
    observed = np.isfinite(Z)
    n, p = Z.shape
    counts = observed.sum(axis=0)
    if (counts < 3).any():
        raise ValueError("PICA/DPER precisa de pelo menos 3 valores observados por variável.")
    mu = np.where(observed, Z, 0.0).sum(axis=0) / counts
    centered = np.where(observed, Z - mu, 0.0)
    variances = (centered ** 2).sum(axis=0) / counts

    complete = observed.all(axis=0)
    cov = np.diag(variances)
    complete_idx = np.flatnonzero(complete)
    if len(complete_idx):
        block = centered[:, complete_idx]
        cov[np.ix_(complete_idx, complete_idx)] = block.T @ block / n

    for i in np.flatnonzero(~complete):
        for j in range(p):
            if j == i or (not complete[j] and j < i):
                continue
            both = observed[:, i] & observed[:, j]
            if both.sum() < 3:
                cov[i, j] = cov[j, i] = 0.0
                continue
            cov[i, j] = cov[j, i] = dper_pair_covariance(
                centered[both, i], centered[both, j], variances[i], variances[j]
            )
    return mu, nearest_psd(cov)


def conditional_expectation(Z: np.ndarray, mu: np.ndarray, cov: np.ndarray, ridge: float = 1e-4) -> np.ndarray:
    """DPEI: imputa E[x_faltante | x_observado] sob normal multivariada, por padrão de ausência."""
    missing = ~np.isfinite(Z)
    completed = Z.copy()
    rows_with_missing = np.flatnonzero(missing.any(axis=1))
    if len(rows_with_missing) == 0:
        return completed
    patterns, inverse = np.unique(missing[rows_with_missing], axis=0, return_inverse=True)
    inverse = np.ravel(inverse)
    for pattern_id, pattern in enumerate(patterns):
        rows = rows_with_missing[inverse == pattern_id]
        mis, obs = np.flatnonzero(pattern), np.flatnonzero(~pattern)
        if len(obs) == 0:
            completed[np.ix_(rows, mis)] = mu[mis]
            continue
        cov_oo = cov[np.ix_(obs, obs)] + ridge * np.eye(len(obs))
        coefficients = np.linalg.solve(cov_oo, cov[np.ix_(obs, mis)])
        completed[np.ix_(rows, mis)] = mu[mis] + (Z[np.ix_(rows, obs)] - mu[obs]) @ coefficients
    return completed


def pica_impute(
    df: pd.DataFrame,
    target_cols: Sequence[str],
    ctx,
    window_fraction: float = 0.75,
    ridge: float = 1e-4,
) -> pd.DataFrame:
    """DPER para os parâmetros + DPEI em janelas cíclicas sobrepostas, com média das imputações."""
    X = ctx.features(df)
    Z, means, scales = standardize_with_nan(X.to_numpy(dtype=float))
    mu, cov = dper_estimate(Z)
    missing = ~np.isfinite(Z)
    incomplete = missing.any(axis=0)
    p = Z.shape[1]
    window = p if window_fraction >= 1 else min(p, max(2, math.ceil(window_fraction * p)))

    sums = np.zeros_like(Z)
    counts = np.zeros_like(Z)
    for start in (range(p) if window < p else [0]):
        cols = (start + np.arange(window)) % p
        if not incomplete[cols].any():
            continue
        sub = conditional_expectation(Z[:, cols], mu[cols], cov[np.ix_(cols, cols)], ridge)
        sub_missing = missing[:, cols]
        sums[:, cols] += np.where(sub_missing, sub, 0.0)
        counts[:, cols] += sub_missing
    completed = np.where(missing, sums / np.maximum(counts, 1), Z)
    return fill_back(df, target_cols, completed * scales + means, X.columns)
