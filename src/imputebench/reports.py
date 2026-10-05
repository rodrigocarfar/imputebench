"""Gráficos e relatórios HTML autocontidos (resultados e trade-off tempo × acurácia)."""
from __future__ import annotations

import base64
import html
import io
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from .analysis import OVERALL, highlights

if TYPE_CHECKING:
    from .benchmark import BenchmarkResult


# ---------------------------------------------------------------------------
# Formatação
# ---------------------------------------------------------------------------

def _num(value, decimals: int = 3) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "–"
    text = f"{float(value):,.{decimals}f}"
    return text.replace(",", "_").replace(".", ",").replace("_", ".")


def _pct(value, decimals: int = 1) -> str:
    return "–" if value is None or not np.isfinite(value) else f"{_num(value, decimals)}%"


def _method_order(result: "BenchmarkResult") -> List[str]:
    ranked = result.overall["metodo"].tolist() if not result.overall.empty else []
    others = [m for m in result.settings.get("methods", []) if m in set(result.raw["metodo"]) and m not in ranked]
    return ranked + others


def _colors(methods: Sequence[str]) -> Dict[str, tuple]:
    import matplotlib

    cmap = matplotlib.colormaps["tab10" if len(methods) <= 10 else "tab20"]
    return {method: cmap(i % cmap.N) for i, method in enumerate(methods)}


# ---------------------------------------------------------------------------
# Gráficos
# ---------------------------------------------------------------------------

def plot_accuracy(result: "BenchmarkResult"):
    """Barras agrupadas: NRMSE médio por técnica e coluna, um painel por cenário (barra de erro = dp)."""
    import matplotlib.pyplot as plt

    nrmse = result.summary[result.summary["metrica"] == "NRMSE"]
    methods = _method_order(result)
    colors = _colors(methods)
    targets = result.settings["target_cols"]
    mechanisms = result.settings["mechanisms"]
    positions = np.arange(len(targets))
    width = 0.8 / max(len(methods), 1)

    fig, axes = plt.subplots(len(mechanisms), 1, figsize=(max(9, 2.2 * len(targets) + 4), 3.4 * len(mechanisms)),
                             sharex=True, squeeze=False, constrained_layout=True)
    for ax, mechanism in zip(axes[:, 0], mechanisms):
        subset = nrmse[nrmse["mecanismo"] == mechanism]
        for i, method in enumerate(methods):
            values = subset[subset["metodo"] == method].set_index("coluna").reindex(targets)
            if values["media"].isna().all():
                continue
            offset = (i - (len(methods) - 1) / 2) * width
            ax.bar(positions + offset, values["media"], width, yerr=values["dp"].fillna(0), capsize=2,
                   color=colors[method], label=method)
        ax.set_title(mechanism, loc="left", fontsize=11)
        ax.set_ylabel("NRMSE")
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[-1, 0].set_xticks(positions, targets)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=min(len(methods), 6), frameon=False)
    fig.suptitle("NRMSE médio por técnica e coluna (menor é melhor)", fontsize=12, x=0.01, ha="left")
    return fig


def plot_tradeoff(result: "BenchmarkResult"):
    """Tempo médio por rodada (escala log) × NRMSE médio, com a fronteira de Pareto em destaque."""
    import matplotlib.pyplot as plt

    table = result.tradeoff
    scenarios = list(dict.fromkeys(table["cenario"]))
    ncols = 2 if len(scenarios) > 1 else 1
    nrows = int(np.ceil(len(scenarios) / ncols))
    colors = _colors(_method_order(result))

    fig, axes = plt.subplots(nrows, ncols, figsize=(6.2 * ncols, 4.6 * nrows), squeeze=False, constrained_layout=True)
    for ax, scenario in zip(axes.flat, scenarios):
        rows = table[table["cenario"] == scenario]
        frontier = rows[rows["pareto"]].sort_values("tempo_medio_s")
        ax.plot(frontier["tempo_medio_s"].clip(lower=1e-6), frontier["nrmse_medio"], color="#0B7A75",
                lw=1.6, zorder=1, label="fronteira de Pareto")
        for row in rows.itertuples():
            x = max(row.tempo_medio_s, 1e-6)
            balanced = "melhor equilíbrio" in row.destaque
            ax.scatter(x, row.nrmse_medio, s=110 if balanced else 55, color=colors.get(row.metodo, "#555"),
                       edgecolor="#0B7A75" if row.pareto else "white", linewidth=2.2 if balanced else 1.2, zorder=3)
            ax.annotate(row.metodo, (x, row.nrmse_medio), textcoords="offset points", xytext=(6, 5), fontsize=8.5,
                        fontweight="bold" if row.pareto else "normal")
        ax.set_xscale("log")
        ax.set_title(scenario, loc="left", fontsize=11)
        ax.set_xlabel("Tempo médio de imputação por rodada (s, escala log)")
        ax.set_ylabel("NRMSE médio (menor é melhor)")
        ax.grid(alpha=0.3, which="both")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    for ax in list(axes.flat)[len(scenarios):]:
        ax.set_visible(False)
    axes.flat[0].legend(loc="upper right", frameon=False, fontsize=8.5)
    fig.suptitle("Trade-off tempo × acurácia", fontsize=12, x=0.01, ha="left")
    return fig


def _figure_png(fig, path: Optional[Path] = None) -> str:
    import matplotlib.pyplot as plt

    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=130, bbox_inches="tight")
    if path is not None:
        path.write_bytes(buffer.getvalue())
    plt.close(fig)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------

CSS = """
:root {
  --paper: #ffffff; --ink: #1c2b39; --muted: #5e6e7e; --rule: #d8e0e8;
  --accent: #0b7a75; --accent-soft: #e6f3f2; --caution: #9a5b0b;
  --serif: Charter, "Bitstream Charter", "Sitka Text", Cambria, Georgia, serif;
  --sans: system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--paper); color: var(--ink); font-family: var(--serif);
       font-size: 17px; line-height: 1.6; }
main { max-width: 1000px; margin: 0 auto; padding: 48px 24px 72px; }
header { border-bottom: 2px solid var(--ink); padding-bottom: 18px; margin-bottom: 32px; }
h1 { font-size: 1.9rem; line-height: 1.2; margin: 0 0 8px; font-weight: 600; }
.context { color: var(--muted); font-family: var(--sans); font-size: 0.86rem; margin: 0; }
.verdict { font-size: 1.55rem; line-height: 1.35; margin: 0 0 36px; max-width: 34em; }
.verdict strong { font-weight: 700; }
h2 { font-size: 1.25rem; margin: 44px 0 6px; font-weight: 600; }
h3 { font-family: var(--sans); font-size: 0.95rem; margin: 26px 0 6px; color: var(--muted); font-weight: 600; }
p, li { max-width: 40em; }
.lead { color: var(--muted); margin-top: 0; }
figure { margin: 18px 0 8px; }
figure img { width: 100%; height: auto; border: 1px solid var(--rule); }
.table-wrap { overflow-x: auto; margin: 10px 0 4px; }
table { border-collapse: collapse; font-family: var(--sans); font-size: 0.86rem;
        font-variant-numeric: tabular-nums; min-width: 60%; }
th, td { padding: 6px 10px; text-align: left; border-bottom: 1px solid var(--rule); white-space: nowrap; }
th { font-weight: 600; color: var(--muted); border-bottom: 1.5px solid var(--ink); }
td.num, th.num { text-align: right; }
td:last-child { white-space: normal; min-width: 8em; }
tr.pareto td { background: var(--accent-soft); }
tr.pareto td:first-child { box-shadow: inset 3px 0 0 var(--accent); }
.tag { color: var(--accent); font-weight: 600; }
.errors li { color: var(--caution); font-family: var(--sans); font-size: 0.86rem; }
.notes { border-top: 1px solid var(--rule); margin-top: 48px; padding-top: 8px; font-size: 0.95rem; }
a { color: var(--accent); }
a:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
@media (max-width: 640px) { body { font-size: 16px; } .verdict { font-size: 1.3rem; } main { padding: 32px 16px; } }
"""


def _table(headers: Sequence[str], rows: Iterable[Sequence], numeric: Iterable[int] = (),
           row_classes: Optional[Sequence[str]] = None) -> str:
    numeric = set(numeric)
    head = "".join(f'<th class="num">{html.escape(h)}</th>' if i in numeric else f"<th>{html.escape(h)}</th>"
                   for i, h in enumerate(headers))
    body = []
    for r, row in enumerate(rows):
        css = f' class="{row_classes[r]}"' if row_classes and row_classes[r] else ""
        cells = "".join(f'<td class="num">{c}</td>' if i in numeric else f"<td>{c}</td>" for i, c in enumerate(row))
        body.append(f"<tr{css}>{cells}</tr>")
    return f'<div class="table-wrap"><table><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def _page(title: str, body: str) -> str:
    return (f'<!DOCTYPE html><html lang="pt-BR"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width, initial-scale=1">'
            f"<title>{html.escape(title)}</title><style>{CSS}</style></head><body><main>{body}</main></body></html>")


def _context_line(result: "BenchmarkResult") -> str:
    s = result.settings
    mar = f" (MAR condicionado a {s['mar_surrogate']})" if s.get("mar_surrogate") else ""
    rows = f"{s['rows_used']:,}".replace(",", ".")
    return html.escape(
        f"{rows} linhas ({s['sample_frac']:.0%} da base) | alvos: {', '.join(s['target_cols'])} | "
        f"{s['missing_rate']:.0%} de faltantes simulados | {s['rounds']} rodadas | "
        f"cenários: {', '.join(s['mechanisms'])}{mar} | gerado em {datetime.now():%d/%m/%Y %H:%M}"
    )


def _e(text) -> str:
    return html.escape(str(text))


def _ranking_verdict(result: "BenchmarkResult") -> str:
    if result.overall.empty:
        return "Nenhuma técnica completou todas as rodadas em todos os cenários."
    top = result.overall["metodo"].tolist()
    scope = "no conjunto dos cenários" if len(result.settings["mechanisms"]) > 1 else f"no cenário {result.settings['mechanisms'][0]}"
    text = f"<strong>{_e(top[0])}</strong> teve o melhor desempenho {scope}"
    if len(top) >= 3:
        text += f", seguida de {_e(top[1])} e {_e(top[2])}."
    elif len(top) == 2:
        text += f", seguida de {_e(top[1])}."
    else:
        text += "."
    return text


def _tradeoff_verdict(result: "BenchmarkResult", scenario: str) -> str:
    marks = highlights(result.tradeoff, scenario)
    if "mais preciso" not in marks:
        return "Não há dados suficientes para o trade-off."
    best, fast, bal = marks["mais preciso"], marks.get("mais rápido"), marks.get("melhor equilíbrio")
    if bal is None or bal["metodo"] == best["metodo"]:
        text = f"<strong>{_e(best['metodo'])}</strong> teve o menor erro e também é o melhor equilíbrio entre tempo e acurácia"
        if fast is not None and fast["metodo"] != best["metodo"]:
            extra = (fast["nrmse_medio"] / best["nrmse_medio"] - 1) * 100
            text += f"; {_e(fast['metodo'])} é o mais rápido, com erro {_pct(extra)} maior."
        else:
            text += "."
        return text
    extra = (bal["nrmse_medio"] / best["nrmse_medio"] - 1) * 100
    ratio = max(best["tempo_medio_s"], 1e-9) / max(bal["tempo_medio_s"], 1e-9)
    speed = f"é {_num(ratio, 0 if ratio >= 10 else 1)}× mais rápida" if ratio >= 1 else \
        f"leva {_num(1 / ratio, 1)}× o tempo dela"
    return (f"<strong>{_e(best['metodo'])}</strong> teve o menor erro. "
            f"<strong>{_e(bal['metodo'])}</strong> fica só {_pct(extra)} acima desse erro e {speed}.")


def _errors_block(result: "BenchmarkResult") -> str:
    if result.errors.empty:
        return ""
    failed = result.errors.drop_duplicates("metodo")
    items = "".join(f"<li><strong>{_e(r.metodo)}</strong>: {_e(r.erro)}</li>" for r in failed.itertuples())
    return f'<h2>Técnicas fora da comparação</h2><ul class="errors">{items}</ul>'


def results_report_html(result: "BenchmarkResult", accuracy_png: str, tradeoff_href: str) -> str:
    s = result.settings
    metric = s["primary_metric"]
    metric_col = f"{metric}_medio"

    overall_rows = [(r.posicao, _e(r.metodo), _num(r.posto_medio, 2), _num(getattr(r, metric_col)))
                    for r in result.overall.itertuples()]
    overall_table = _table(["Posição", "Técnica", "Posto médio", f"{metric} médio"], overall_rows, numeric={0, 2, 3})

    by_scenario = []
    for mechanism in s["mechanisms"]:
        rows = result.ranking[result.ranking["mecanismo"] == mechanism]
        by_scenario.append(f"<h3>{_e(mechanism)}</h3>" + _table(
            ["Posição", "Técnica", "Posto médio", f"{metric} médio"],
            [(r.posicao, _e(r.metodo), _num(r.posto_medio, 2), _num(r[metric_col]))
             for _, r in rows.iterrows()],
            numeric={0, 2, 3},
        ))

    nrmse = result.summary[result.summary["metrica"] == "NRMSE"]
    pivot = nrmse.pivot_table(index="metodo", columns=["mecanismo", "coluna"], values="media")
    order = [m for m in _method_order(result) if m in pivot.index]
    pivot = pivot.reindex(index=order, columns=[(m, c) for m in s["mechanisms"] for c in s["target_cols"]
                                                if (m, c) in pivot.columns])
    detail = _table(["Técnica"] + [f"{m} | {c}" for m, c in pivot.columns],
                    [[_e(idx)] + [_num(v) for v in row] for idx, row in pivot.iterrows()],
                    numeric=set(range(1, len(pivot.columns) + 1)))

    config_rows = [
        ("Linhas usadas", f"{s['rows_used']:,} de {s['rows_total']:,}".replace(",", ".")),
        ("Linhas descartadas (faltantes reais nos alvos)", s["rows_dropped"]),
        ("Fração da base", f"{s['sample_frac']:.0%}"),
        ("Faltantes simulados por coluna", f"{s['missing_rate']:.0%}"),
        ("Rodadas", s["rounds"]),
        ("Semente", s["seed"]),
        ("Variável que condiciona o MAR", s.get("mar_surrogate") or "–"),
        ("Categóricas como preditoras", "sim" if s["include_categoricals"] else "não"),
        ("Métrica principal", metric),
        ("Técnicas", ", ".join(s["methods"])),
    ]
    config = _table(["Parâmetro", "Valor"], [(_e(k), _e(v)) for k, v in config_rows])

    body = f"""
<header><h1>Resultados do benchmark de imputação</h1><p class="context">{_context_line(result)}</p></header>
<p class="verdict">{_ranking_verdict(result)}</p>
<h2>Ranking geral</h2>
<p class="lead">Posto médio do {metric} entre as colunas e os cenários (1 = melhor). Veja também o
<a href="{_e(tradeoff_href)}">relatório de trade-off entre tempo e acurácia</a>.</p>
{overall_table}
<h2>Ranking por cenário</h2>
{''.join(by_scenario)}
<h2>NRMSE por técnica e coluna</h2>
<figure><img alt="NRMSE médio por técnica, coluna e cenário" src="data:image/png;base64,{accuracy_png}"></figure>
{detail}
{_errors_block(result)}
<section class="notes">
<h2>Como ler</h2>
<p>O <strong>NRMSE</strong> é o RMSE dividido pelo desvio-padrão da coluna na amostra completa. Por não ter
unidade, ele permite comparar colunas de escalas diferentes: 1,0 equivale a errar, em média, um desvio-padrão.</p>
<p>Em cada cenário e coluna, as técnicas recebem um posto pelo {metric} médio; a nota do cenário é a média desses
postos, e a nota geral é a média entre os cenários. Postos indicam ordem, não distância: consulte o {metric} e o
intervalo de confiança (arquivo <code>metricas_resumo.csv</code>) para saber se uma diferença é relevante.</p>
<p>MCAR apaga valores ao acaso; MAR faz a ausência depender de outra coluna observada; MNAR faz a ausência depender
do próprio valor apagado. Técnicas que preservam a distribuição (como PMM e missRanger) tendem a ter erro quadrático
maior que as que preveem a média condicional, por construção.</p>
<h2>Configuração</h2>
{config}
</section>"""
    return _page("Resultados do benchmark de imputação", body)


def tradeoff_report_html(result: "BenchmarkResult", tradeoff_png: str, results_href: str) -> str:
    table = result.tradeoff
    scenarios = list(dict.fromkeys(table["cenario"]))
    main_scenario = OVERALL if OVERALL in scenarios else scenarios[0]
    baseline = result.settings.get("baseline")
    tolerance = result.settings.get("tradeoff_tolerance", 0.02)

    sections = []
    for scenario in [main_scenario] + [sc for sc in scenarios if sc != main_scenario]:
        rows = table[table["cenario"] == scenario]
        sections.append(f"<h3>{_e(scenario)}</h3>" + _table(
            ["Técnica", "Tempo médio (s)", "Tempo relativo", "NRMSE médio", "Erro vs melhor",
             f"Ganho vs {baseline or 'base'}", "Destaque"],
            [(_e(r.metodo), _num(r.tempo_medio_s, 3), f"{_num(r.tempo_relativo, 1)}×", _num(r.nrmse_medio),
              f"+{_pct(r.erro_vs_melhor_pct)}", _pct(r.ganho_vs_baseline_pct),
              f'<span class="tag">{_e(r.destaque)}</span>' if r.destaque else "")
             for r in rows.itertuples()],
            numeric={1, 2, 3, 4, 5},
            row_classes=["pareto" if p else "" for p in rows["pareto"]],
        ))

    marks = highlights(table, main_scenario)
    cards = []
    for label, explanation in (
        ("mais preciso", "menor NRMSE médio"),
        ("melhor equilíbrio", f"mais rápida com erro até {_pct(tolerance * 100)} acima do melhor"),
        ("mais rápido", "menor tempo médio"),
    ):
        if label in marks:
            r = marks[label]
            cards.append(f"<li><strong>{_e(label.capitalize())}:</strong> {_e(r['metodo'])} "
                         f"({explanation}; NRMSE {_num(r['nrmse_medio'])}, {_num(r['tempo_medio_s'], 3)} s por rodada)</li>")

    body = f"""
<header><h1>Trade-off entre tempo de processamento e acurácia</h1><p class="context">{_context_line(result)}</p></header>
<p class="verdict">{_tradeoff_verdict(result, main_scenario)}</p>
<ul>{''.join(cards)}</ul>
<figure><img alt="Tempo médio por rodada versus NRMSE médio, por cenário" src="data:image/png;base64,{tradeoff_png}"></figure>
<h2>Tempo e acurácia por cenário</h2>
<p class="lead">Linhas com fundo verde estão na fronteira de Pareto: nenhuma outra técnica é, ao mesmo tempo, mais rápida e
mais precisa. Ranking completo no <a href="{_e(results_href)}">relatório de resultados</a>.</p>
{''.join(sections)}
{_errors_block(result)}
<section class="notes">
<h2>Como os números foram calculados</h2>
<p><strong>Tempo</strong> é a duração só da imputação (sem a simulação de faltantes e sem o cálculo das métricas),
em segundos, na média das rodadas. Ele depende do hardware e do paralelismo (<code>n_jobs={_e(result.settings['n_jobs'])}</code>):
compare técnicas dentro do mesmo relatório, não entre máquinas diferentes.</p>
<p><strong>Acurácia</strong> é o NRMSE médio entre as colunas-alvo. <strong>Tempo relativo</strong> divide o tempo de
cada técnica pelo da mais rápida. <strong>Ganho</strong> é a redução percentual do NRMSE em relação a {_e(baseline or 'uma técnica de base')}.</p>
<p><strong>Melhor equilíbrio</strong> é a técnica mais rápida cujo NRMSE fica até {_pct(tolerance * 100)} acima do menor
NRMSE do cenário (parâmetro <code>tradeoff_tolerance</code>). O critério depende só da técnica mais precisa, então
incluir ou remover outras técnicas não muda a escolha. A coluna <strong>Erro vs melhor</strong> mostra essa distância.</p>
<p>O cenário <strong>Geral</strong> é a média entre os cenários, só com técnicas avaliadas em todos eles.</p>
</section>"""
    return _page("Trade-off tempo × acurácia", body)


def result_snippet_html(result: "BenchmarkResult") -> str:
    """Resumo exibido quando o resultado é a última expressão de uma célula do Jupyter."""
    best = result.best_methods
    rows = "".join(
        "<tr>" + "".join(f"<td style='padding:4px 10px'>{_e(v) if v is not None else '–'}</td>" for v in r) + "</tr>"
        for r in best[["cenario", "melhor", "top3", "mais_rapido", "melhor_equilibrio"]].itertuples(index=False)
    )
    head = "".join(f"<th style='padding:4px 10px;text-align:left'>{h}</th>"
                   for h in ("Cenário", "Melhor", "Top 3", "Mais rápido", "Melhor equilíbrio"))
    scenario = OVERALL if OVERALL in set(result.tradeoff.get("cenario", [])) else result.settings["mechanisms"][0]
    verdict = _tradeoff_verdict(result, scenario) if not result.tradeoff.empty else ""
    failed = ""
    if not result.errors.empty:
        failed = "<p style='color:#9a5b0b'>Fora da comparação: " + ", ".join(
            _e(m) for m in result.errors["metodo"].unique()) + "</p>"
    return (f"<div><p style='color:#5e6e7e'>{_context_line(result)}</p>"
            f"<table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>"
            f"<p>{verdict}</p>{failed}"
            "<p style='color:#5e6e7e'>Use <code>result.save('pasta')</code> para gerar os relatórios completos.</p></div>")


def save_all(result: "BenchmarkResult", directory: Path) -> Dict[str, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    paths = {
        "relatorio_resultados": directory / "relatorio_resultados.html",
        "relatorio_tradeoff": directory / "relatorio_tradeoff.html",
        "resultados_por_rodada": directory / "resultados_por_rodada.csv",
        "metricas_resumo": directory / "metricas_resumo.csv",
        "ranking_por_cenario": directory / "ranking_por_cenario.csv",
        "ranking_geral": directory / "ranking_geral.csv",
        "tradeoff": directory / "tradeoff_tempo_acuracia.csv",
        "erros": directory / "erros.csv",
        "grafico_acuracia": directory / "acuracia_por_coluna.png",
        "grafico_tradeoff": directory / "tradeoff_tempo_acuracia.png",
    }
    result.raw.to_csv(paths["resultados_por_rodada"], index=False)
    result.summary.to_csv(paths["metricas_resumo"], index=False)
    result.ranking.to_csv(paths["ranking_por_cenario"], index=False)
    result.overall.to_csv(paths["ranking_geral"], index=False)
    result.tradeoff.to_csv(paths["tradeoff"], index=False)
    result.errors.to_csv(paths["erros"], index=False)

    accuracy_png = _figure_png(plot_accuracy(result), paths["grafico_acuracia"])
    tradeoff_png = _figure_png(plot_tradeoff(result), paths["grafico_tradeoff"])
    paths["relatorio_resultados"].write_text(
        results_report_html(result, accuracy_png, paths["relatorio_tradeoff"].name), encoding="utf-8")
    paths["relatorio_tradeoff"].write_text(
        tradeoff_report_html(result, tradeoff_png, paths["relatorio_resultados"].name), encoding="utf-8")
    return paths
