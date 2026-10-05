"""Agregação dos resultados: resumo estatístico, ranking e trade-off tempo × acurácia."""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from .metrics import HIGHER_IS_BETTER, METRIC_NAMES

OVERALL = "Geral"
TRADEOFF_METRIC = "NRMSE"


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    """Média, desvio-padrão (ddof=1), mínimo, máximo e IC 95% (t de Student) por cenário, técnica, coluna e métrica."""
    long = raw.melt(
        id_vars=["mecanismo", "metodo", "rodada", "coluna"],
        value_vars=list(METRIC_NAMES),
        var_name="metrica",
        value_name="valor",
    )
    summary = (
        long.groupby(["mecanismo", "metodo", "coluna", "metrica"], sort=False)["valor"]
        .agg(media="mean", dp="std", min="min", max="max", rodadas="count")
        .reset_index()
    )
    n = summary["rodadas"].to_numpy()
    t_critical = stats.t.ppf(0.975, np.maximum(n - 1, 1))
    summary["ic95"] = np.where(n > 1, t_critical * summary["dp"] / np.sqrt(np.maximum(n, 1)), np.nan)
    return summary


def rank_methods(summary: pd.DataFrame, primary_metric: str, rounds: int, mechanisms: Sequence[str]):
    """Posto médio da métrica principal entre as colunas, por cenário e geral.

    Em cada cenário e coluna, as técnicas recebem um posto (1 = melhor). A nota no cenário é a média
    dos postos entre as colunas; a nota geral é a média entre os cenários (só técnicas que rodaram em todos).
    Entram apenas técnicas que completaram todas as rodadas.
    """
    primary = summary[(summary["metrica"] == primary_metric) & (summary["rodadas"] == rounds)].copy()
    if primary.empty:
        empty = pd.DataFrame(columns=["mecanismo", "posicao", "metodo", "posto_medio", f"{primary_metric}_medio"])
        return empty, empty.drop(columns="mecanismo")

    ascending = primary_metric not in HIGHER_IS_BETTER
    primary["posto"] = primary.groupby(["mecanismo", "coluna"])["media"].rank(method="average", ascending=ascending)
    metric_col = f"{primary_metric}_medio"
    ranking = (
        primary.groupby(["mecanismo", "metodo"], as_index=False)
        .agg(posto_medio=("posto", "mean"), **{metric_col: ("media", "mean")})
    )
    ranking["posicao"] = ranking.groupby("mecanismo")["posto_medio"].rank(method="min").astype(int)
    ranking["mecanismo"] = pd.Categorical(ranking["mecanismo"], categories=list(mechanisms), ordered=True)
    ranking = ranking.sort_values(["mecanismo", "posicao", "metodo"])[
        ["mecanismo", "posicao", "metodo", "posto_medio", metric_col]
    ].reset_index(drop=True)
    ranking["mecanismo"] = ranking["mecanismo"].astype(str)

    coverage = ranking.groupby("metodo")["mecanismo"].nunique()
    full = coverage[coverage == len(mechanisms)].index
    overall = (
        ranking[ranking["metodo"].isin(full)]
        .groupby("metodo", as_index=False)[["posto_medio", metric_col]].mean()
    )
    overall["posicao"] = overall["posto_medio"].rank(method="min").astype(int)
    overall = overall.sort_values(["posicao", "metodo"])[["posicao", "metodo", "posto_medio", metric_col]]
    return ranking, overall.reset_index(drop=True)


def _pareto_mask(times: np.ndarray, errors: np.ndarray) -> np.ndarray:
    """True para técnicas não dominadas (nenhuma outra é ao mesmo tempo mais rápida e mais precisa)."""
    efficient = np.ones(len(times), dtype=bool)
    for i in range(len(times)):
        dominated = (times <= times[i]) & (errors <= errors[i]) & ((times < times[i]) | (errors < errors[i]))
        efficient[i] = not dominated.any()
    return efficient


def _annotate(group: pd.DataFrame, baseline: Optional[str], tolerance: float) -> pd.DataFrame:
    group = group.copy()
    times = np.maximum(group["tempo_medio_s"].to_numpy(dtype=float), 1e-6)
    errors = group["nrmse_medio"].to_numpy(dtype=float)

    group["tempo_relativo"] = times / times.min()
    group["erro_vs_melhor_pct"] = (errors / errors.min() - 1) * 100 if errors.min() > 0 else np.nan
    if baseline is not None and baseline in set(group["metodo"]):
        base = float(group.loc[group["metodo"] == baseline, "nrmse_medio"].iloc[0])
        group["ganho_vs_baseline_pct"] = (base - errors) / base * 100 if base > 0 else np.nan
    else:
        group["ganho_vs_baseline_pct"] = np.nan
    group["pareto"] = _pareto_mask(times, errors)

    # "Melhor equilíbrio": a técnica mais rápida cujo erro fica até `tolerance` acima do menor erro.
    # O critério não depende das demais técnicas do benchmark, só da mais precisa.
    acceptable = np.flatnonzero(errors <= errors.min() * (1 + tolerance))
    balanced = acceptable[np.argmin(times[acceptable])]

    labels = [[] for _ in range(len(group))]
    labels[int(np.argmin(errors))].append("mais preciso")
    labels[int(np.argmin(times))].append("mais rápido")
    labels[int(balanced)].append("melhor equilíbrio")
    group["destaque"] = [", ".join(item) for item in labels]
    return group


def compute_tradeoff(
    raw: pd.DataFrame,
    rounds: int,
    mechanisms: Sequence[str],
    baseline: Optional[str] = "Mean",
    tolerance: float = 0.02,
) -> pd.DataFrame:
    """Tempo médio de imputação × NRMSE médio por cenário (e geral), com fronteira de Pareto e destaques.

    O eixo de acurácia é sempre o NRMSE médio entre as colunas, por ser adimensional e comparável entre colunas.
    "Melhor equilíbrio" é a técnica mais rápida com NRMSE até `tolerance` (ex.: 0.02 = 2%) acima do menor.
    """
    if raw.empty:
        return pd.DataFrame()
    per_round = (
        raw.groupby(["mecanismo", "metodo", "rodada"], sort=False)
        .agg(tempo_s=("tempo_s", "first"), nrmse=(TRADEOFF_METRIC, "mean"))
        .reset_index()
    )
    complete = per_round.groupby(["mecanismo", "metodo"])["rodada"].transform("nunique") == rounds
    per_round = per_round[complete]
    if per_round.empty:
        return pd.DataFrame()

    table = (
        per_round.groupby(["mecanismo", "metodo"], sort=False)
        .agg(tempo_medio_s=("tempo_s", "mean"), tempo_dp_s=("tempo_s", "std"),
             nrmse_medio=("nrmse", "mean"), nrmse_dp=("nrmse", "std"))
        .reset_index()
        .rename(columns={"mecanismo": "cenario"})
    )
    coverage = table.groupby("metodo")["cenario"].nunique()
    full = coverage[coverage == len(mechanisms)].index
    if len(mechanisms) > 1 and len(full):
        overall = (
            table[table["metodo"].isin(full)]
            .groupby("metodo", as_index=False)[["tempo_medio_s", "nrmse_medio"]].mean()
            .assign(cenario=OVERALL, tempo_dp_s=np.nan, nrmse_dp=np.nan)
        )
        table = pd.concat([table, overall], ignore_index=True)

    order = list(mechanisms) + ([OVERALL] if OVERALL in set(table["cenario"]) else [])
    annotated = [_annotate(table[table["cenario"] == scenario], baseline, tolerance) for scenario in order]
    result = pd.concat(annotated, ignore_index=True)
    columns = ["cenario", "metodo", "tempo_medio_s", "tempo_dp_s", "nrmse_medio", "nrmse_dp",
               "erro_vs_melhor_pct", "ganho_vs_baseline_pct", "tempo_relativo", "pareto", "destaque"]
    result = result[columns]
    result["_ordem"] = result["cenario"].map({name: i for i, name in enumerate(order)})
    return result.sort_values(["_ordem", "nrmse_medio"]).drop(columns="_ordem").reset_index(drop=True)


def highlights(tradeoff: pd.DataFrame, scenario: str) -> Dict[str, pd.Series]:
    """Linhas destacadas ("mais preciso", "mais rápido", "melhor equilíbrio") de um cenário."""
    rows = tradeoff[tradeoff["cenario"] == scenario]
    found = {}
    for label in ("mais preciso", "mais rápido", "melhor equilíbrio"):
        match = rows[rows["destaque"].str.contains(label, regex=False)]
        if not match.empty:
            found[label] = match.iloc[0]
    return found
