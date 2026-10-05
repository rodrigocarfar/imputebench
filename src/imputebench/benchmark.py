"""Função principal: simula missingness, roda as técnicas e consolida os resultados."""
from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd

from .analysis import OVERALL, compute_tradeoff, highlights, rank_methods, summarize
from .features import categorical_columns
from .imputers import ImputeContext, available_methods, get_imputer, impute
from .metrics import METRIC_NAMES, compute_metrics
from .missingness import MECHANISMS, choose_mar_surrogate, simulate_missingness


def _fmt(value: float, decimals: int = 3) -> str:
    return f"{value:,.{decimals}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def _int(value: int) -> str:
    return f"{value:,}".replace(",", ".")


@dataclass
class BenchmarkResult:
    """Resultados de `run_benchmark`.

    Atributos principais:
        ranking   posição de cada técnica em cada cenário (MCAR, MAR, MNAR)
        overall   ranking geral (média entre cenários)
        tradeoff  tempo médio × NRMSE médio, com fronteira de Pareto e destaques
        summary   todas as métricas por cenário, técnica e coluna (média, dp, IC 95%)
        raw       resultados de cada rodada e coluna
        errors    técnicas que falharam ou foram puladas
    """

    raw: pd.DataFrame
    summary: pd.DataFrame
    ranking: pd.DataFrame
    overall: pd.DataFrame
    tradeoff: pd.DataFrame
    errors: pd.DataFrame
    settings: Dict[str, Any] = field(default_factory=dict)

    # --- consultas rápidas -------------------------------------------------
    def top(self, n: int = 3, mechanism: Optional[str] = None) -> List[str]:
        """As n melhores técnicas no geral ou em um cenário."""
        table = self.overall if mechanism is None else self.ranking[self.ranking["mecanismo"] == mechanism]
        return table.sort_values("posicao")["metodo"].head(n).tolist()

    @property
    def best_methods(self) -> pd.DataFrame:
        """Melhor técnica de cada cenário e no geral, com o destaque de equilíbrio do trade-off."""
        rows = []
        scenarios = list(self.settings.get("mechanisms", [])) + ([OVERALL] if not self.overall.empty else [])
        for scenario in scenarios:
            top = self.top(3, None if scenario == OVERALL else scenario)
            marks = highlights(self.tradeoff, scenario) if not self.tradeoff.empty else {}
            rows.append({
                "cenario": scenario,
                "melhor": top[0] if top else None,
                "top3": ", ".join(top),
                "mais_rapido": marks["mais rápido"]["metodo"] if "mais rápido" in marks else None,
                "melhor_equilibrio": marks["melhor equilíbrio"]["metodo"] if "melhor equilíbrio" in marks else None,
            })
        return pd.DataFrame(rows)

    def summary_text(self) -> str:
        s = self.settings
        lines = [
            "Benchmark de imputação",
            f"  amostra: {_int(s['rows_used'])} linhas ({s['sample_frac']:.0%} de {_int(s['rows_total'])})",
            f"  alvos: {', '.join(s['target_cols'])} | faltantes simulados: {s['missing_rate']:.0%} | rodadas: {s['rounds']}",
            f"  cenários: {', '.join(s['mechanisms'])}"
            + (f" (MAR condicionado a {s['mar_surrogate']})" if s.get("mar_surrogate") else ""),
            "",
            f"Melhores técnicas (posto médio do {s['primary_metric']} entre colunas; 1 = melhor):",
        ]
        if not self.overall.empty:
            ranked = ", ".join(f"{r.posicao}º {r.metodo} ({_fmt(r.posto_medio, 2)})" for r in self.overall.head(3).itertuples())
            lines.append(f"  {OVERALL}: {ranked}")
        for mechanism in s["mechanisms"]:
            lines.append(f"  {mechanism}: {', '.join(self.top(3, mechanism))}")
        if not self.tradeoff.empty:
            scenario = OVERALL if OVERALL in set(self.tradeoff["cenario"]) else s["mechanisms"][0]
            lines += ["", f"Trade-off tempo × acurácia ({scenario}):"]
            for label, row in highlights(self.tradeoff, scenario).items():
                lines.append(
                    f"  {label}: {row['metodo']} (NRMSE {_fmt(row['nrmse_medio'])}, "
                    f"{_fmt(row['tempo_medio_s'], 2)} s por rodada)"
                )
        if not self.errors.empty:
            failed = self.errors.drop_duplicates("metodo")
            lines += ["", "Técnicas com erro ou não instaladas (fora do ranking):"]
            lines += [f"  {r.metodo}: {r.erro}" for r in failed.itertuples()]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary_text()

    def _repr_html_(self) -> str:
        from .reports import result_snippet_html

        return result_snippet_html(self)

    # --- gráficos e relatórios --------------------------------------------
    def plot_accuracy(self):
        from .reports import plot_accuracy

        return plot_accuracy(self)

    def plot_tradeoff(self):
        from .reports import plot_tradeoff

        return plot_tradeoff(self)

    def save(self, directory: Union[str, Path] = "resultados_imputacao") -> Dict[str, Path]:
        """Grava CSVs, gráficos e os relatórios HTML (resultados e trade-off) em `directory`."""
        from .reports import save_all

        return save_all(self, Path(directory))


def run_benchmark(
    df: pd.DataFrame,
    target_cols: Union[str, Sequence[str]],
    sample_frac: float = 1.0,
    missing_rate: float = 0.10,
    *,
    mechanisms: Sequence[str] = MECHANISMS,
    methods: Optional[Sequence[str]] = None,
    rounds: int = 5,
    seed: int = 42,
    mar_surrogate: Optional[str] = None,
    missingness_strength: float = 2.0,
    include_categoricals: bool = True,
    max_categories: int = 50,
    primary_metric: str = "NRMSE",
    baseline: Optional[str] = "Mean",
    tradeoff_tolerance: float = 0.02,
    n_jobs: int = -1,
    method_params: Optional[Mapping[str, Mapping[str, Any]]] = None,
    checkpoint_path: Optional[Union[str, Path]] = None,
    verbose: bool = True,
) -> BenchmarkResult:
    """Compara técnicas de imputação nas colunas `target_cols` de `df`.

    Parâmetros principais:
        df            DataFrame de entrada (as colunas não-alvo servem de preditores).
        target_cols   colunas numéricas onde os faltantes serão simulados e imputados.
        sample_frac   fração das linhas usada (0 < sample_frac <= 1), amostrada com `seed`.
        missing_rate  fração de valores apagados em cada coluna-alvo (0 < missing_rate < 1).

    Parâmetros opcionais:
        mechanisms    cenários a simular: "MCAR", "MAR", "MNAR".
        methods       técnicas a comparar (padrão: todas as instaladas; veja `list_methods()`).
        rounds        rodadas independentes por técnica e cenário (use 2 ou mais para ter desvio-padrão).
        mar_surrogate coluna que condiciona o MAR (padrão: escolhida automaticamente).
        method_params parâmetros por técnica, ex.: {"KNN": {"n_neighbors": 10}}.
        tradeoff_tolerance  folga de erro aceita no "melhor equilíbrio" (0.02 = técnica mais rápida
                      com NRMSE até 2% acima do melhor).
        n_jobs        paralelismo das técnicas que o suportam (afeta os tempos medidos).

    Linhas com faltantes reais nas colunas-alvo são descartadas, pois não há valor verdadeiro para comparar.
    """
    log = print if verbose else (lambda *args, **kwargs: None)
    target_cols = [target_cols] if isinstance(target_cols, str) else list(target_cols)
    method_params = dict(method_params or {})
    mechanisms = list(mechanisms)

    # --- validação ---------------------------------------------------------
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df precisa ser um pandas.DataFrame.")
    if not target_cols:
        raise ValueError("Informe ao menos uma coluna em target_cols.")
    missing_cols = [col for col in target_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Colunas inexistentes: {missing_cols}. Colunas do DataFrame: {list(df.columns)[:40]}.")
    non_numeric = [col for col in target_cols if not pd.api.types.is_numeric_dtype(df[col])]
    if non_numeric:
        raise ValueError(f"As colunas-alvo precisam ser numéricas: {non_numeric}.")
    if not 0 < sample_frac <= 1:
        raise ValueError("sample_frac deve estar em (0, 1]; ex.: 0.1 para usar 10% das linhas.")
    if not 0 < missing_rate < 1:
        raise ValueError("missing_rate deve estar em (0, 1); ex.: 0.2 para 20% de faltantes.")
    if tradeoff_tolerance < 0:
        raise ValueError("tradeoff_tolerance não pode ser negativa.")
    if rounds < 1:
        raise ValueError("rounds deve ser pelo menos 1.")
    unknown = [m for m in mechanisms if m not in MECHANISMS]
    if unknown or not mechanisms:
        raise ValueError(f"Mecanismos inválidos: {unknown or mechanisms}. Use {MECHANISMS}.")
    if primary_metric not in METRIC_NAMES:
        raise ValueError(f"primary_metric deve ser uma de {METRIC_NAMES}.")

    # --- amostra -------------------------------------------------------------
    data = df.sample(frac=sample_frac, random_state=seed) if sample_frac < 1 else df
    data = data.reset_index(drop=True).copy()
    incomplete = data[target_cols].isna().any(axis=1)
    if incomplete.any():
        warnings.warn(
            f"{int(incomplete.sum())} linhas têm faltantes reais nas colunas-alvo e foram descartadas.",
            stacklevel=2,
        )
        data = data[~incomplete].reset_index(drop=True)
    if len(data) < 30:
        raise ValueError(f"Só restaram {len(data)} linhas; aumente sample_frac ou revise os dados.")
    constant = [col for col in target_cols if data[col].nunique() < 2]
    if constant:
        raise ValueError(f"Colunas-alvo constantes na amostra: {constant}.")

    # --- MAR -----------------------------------------------------------------
    surrogate = None
    if "MAR" in mechanisms:
        surrogate = mar_surrogate or choose_mar_surrogate(data, target_cols)
        if surrogate is None:
            warnings.warn("Nenhuma coluna numérica completa fora dos alvos para condicionar o MAR; "
                          "o cenário MAR foi removido.", stacklevel=2)
            mechanisms.remove("MAR")
        elif surrogate in target_cols or surrogate not in data.columns or data[surrogate].isna().any():
            raise ValueError(f"mar_surrogate={surrogate!r} precisa existir, estar completa e não ser alvo.")
        if not mechanisms:
            raise ValueError("Nenhum mecanismo restante para avaliar.")

    # --- técnicas --------------------------------------------------------------
    if methods is None:
        methods = available_methods()
        skipped = [name for name in _registered_names() if name not in methods]
        if skipped:
            log(f"Técnicas não instaladas (puladas): {', '.join(skipped)}. Veja imputebench.list_methods().")
    methods = list(methods)
    for name in methods:
        get_imputer(name)  # falha cedo se o nome não existir

    if include_categoricals:
        _, dropped = categorical_columns(data, max_categories)
        if dropped:
            log(f"Categóricas com mais de {max_categories} níveis ignoradas como preditoras: {', '.join(dropped)}.")

    ctx = ImputeContext(seed=seed, include_categoricals=include_categoricals,
                        max_categories=max_categories, n_jobs=n_jobs)
    scales = {col: float(data[col].std()) for col in target_cols}

    log(f"{_int(len(data))} linhas | alvos: {', '.join(target_cols)} | faltantes: {missing_rate:.0%} | "
        f"cenários: {', '.join(mechanisms)} | técnicas: {len(methods)} | rodadas: {rounds}")

    # --- execução ----------------------------------------------------------------
    raw_rows: List[Dict[str, Any]] = []
    error_rows: List[Dict[str, Any]] = []
    unavailable: Dict[str, str] = {}
    masks_cache: Dict[Any, Any] = {}

    for mechanism in mechanisms:
        for method in methods:
            if method in unavailable:
                error_rows.append({"mecanismo": mechanism, "metodo": method, "rodada": None,
                                   "erro": f"pulado: {unavailable[method]}"})
                continue
            times = []
            for round_id in range(rounds):
                round_seed = seed + round_id + 1
                key = (mechanism, round_id)
                if key not in masks_cache:
                    masks_cache[key] = simulate_missingness(
                        data, target_cols, missing_rate, mechanism, seed=round_seed,
                        surrogate=surrogate, strength=missingness_strength,
                    )
                masked, masks = masks_cache[key]
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        start = time.perf_counter()
                        imputed = impute(masked, method, target_cols, replace(ctx, seed=round_seed),
                                         **method_params.get(method, {}))
                        elapsed = time.perf_counter() - start
                except ImportError as exc:
                    unavailable[method] = str(exc)
                    error_rows.append({"mecanismo": mechanism, "metodo": method, "rodada": round_id,
                                       "erro": f"ImportError: {exc}"})
                    break
                except Exception as exc:  # registra e segue para a próxima técnica
                    error_rows.append({"mecanismo": mechanism, "metodo": method, "rodada": round_id,
                                       "erro": f"{type(exc).__name__}: {exc}"})
                    break
                times.append(elapsed)
                for col in target_cols:
                    mask = masks[col]
                    metrics = compute_metrics(
                        data[col].to_numpy(dtype=float)[mask],
                        imputed[col].to_numpy(dtype=float)[mask],
                        scale=scales[col],
                    )
                    raw_rows.append({"mecanismo": mechanism, "metodo": method, "rodada": round_id,
                                     "semente": round_seed, "coluna": col, "tempo_s": elapsed, **metrics})
            status = f"{len(times)}/{rounds} rodadas" + (f", {np.mean(times):.2f} s/rodada" if times else "")
            log(f"  {mechanism:<4} | {method:<11} {status}" + ("" if len(times) == rounds else "  (erro)"))
            if checkpoint_path:
                pd.DataFrame(raw_rows).to_csv(checkpoint_path, index=False)

    raw = pd.DataFrame(raw_rows)
    errors = pd.DataFrame(error_rows, columns=["mecanismo", "metodo", "rodada", "erro"])
    errors["rodada"] = errors["rodada"].astype("Int64")
    if raw.empty:
        raise RuntimeError("Nenhuma técnica concluiu. Erros:\n" + errors.to_string(index=False))

    summary = summarize(raw)
    ranking, overall = rank_methods(summary, primary_metric, rounds, mechanisms)
    tradeoff = compute_tradeoff(raw, rounds, mechanisms, baseline=baseline, tolerance=tradeoff_tolerance)
    settings = {
        "target_cols": target_cols, "sample_frac": sample_frac, "missing_rate": missing_rate,
        "mechanisms": mechanisms, "methods": methods, "rounds": rounds, "seed": seed,
        "mar_surrogate": surrogate, "missingness_strength": missingness_strength,
        "include_categoricals": include_categoricals, "max_categories": max_categories,
        "primary_metric": primary_metric, "baseline": baseline, "tradeoff_tolerance": tradeoff_tolerance,
        "n_jobs": n_jobs,
        "rows_total": len(df), "rows_used": len(data), "rows_dropped": int(incomplete.sum()),
    }
    result = BenchmarkResult(raw, summary, ranking, overall, tradeoff, errors, settings)
    if verbose:
        print()
        print(result.summary_text())
    return result


def _registered_names() -> List[str]:
    from .imputers import _REGISTRY

    return list(_REGISTRY)
