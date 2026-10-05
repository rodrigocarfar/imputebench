import numpy as np
import pandas as pd
import pytest

from imputebench import make_synthetic_dataset, run_benchmark

TARGETS = ["x1", "x2", "gasto"]
FAST = ["Mean", "Median", "KNN", "MICE", "PICA"]


@pytest.fixture(scope="module")
def result():
    df = make_synthetic_dataset(n=3000)
    return run_benchmark(df, TARGETS, sample_frac=0.5, missing_rate=0.15, methods=FAST, rounds=2,
                         n_jobs=1, verbose=False)


def test_estrutura_dos_resultados(result):
    assert result.settings["rows_used"] == 1500
    assert set(result.raw["metodo"]) == set(FAST)
    assert set(result.overall["metodo"]) == set(FAST)
    assert result.overall["posicao"].min() == 1
    assert len(result.top(3)) == 3


def test_tecnica_multivariada_supera_a_media(result):
    assert result.top(1)[0] != "Mean"


def test_tradeoff(result):
    geral = result.tradeoff[result.tradeoff["cenario"] == "Geral"]
    assert len(geral) == len(FAST)
    assert geral["pareto"].any()
    labels = ", ".join(geral["destaque"])
    for label in ("mais preciso", "mais rápido", "melhor equilíbrio"):
        assert label in labels
    balanced = geral[geral["destaque"].str.contains("melhor equilíbrio")].iloc[0]
    assert balanced["nrmse_medio"] <= geral["nrmse_medio"].min() * 1.02 + 1e-12


def test_salvar_relatorios(result, tmp_path):
    paths = result.save(tmp_path)
    for path in paths.values():
        assert path.exists() and path.stat().st_size > 0
    html = paths["relatorio_tradeoff"].read_text(encoding="utf-8")
    assert "Trade-off" in html and "data:image/png;base64" in html


def test_linhas_com_faltante_real_nos_alvos_sao_descartadas():
    df = make_synthetic_dataset(n=400)
    df.loc[:9, "x1"] = np.nan
    with pytest.warns(UserWarning):
        res = run_benchmark(df, ["x1"], missing_rate=0.1, mechanisms=["MCAR"], methods=["Mean"],
                            rounds=1, verbose=False)
    assert res.settings["rows_used"] == 390


def test_tecnica_com_erro_nao_derruba_o_benchmark():
    from imputebench import register_imputer
    from imputebench.imputers import _REGISTRY

    @register_imputer("Quebrada_teste")
    def broken(df, target_cols, ctx):
        raise RuntimeError("falha proposital")

    try:
        res = run_benchmark(make_synthetic_dataset(n=300), ["x1"], mechanisms=["MCAR"],
                            methods=["Mean", "Quebrada_teste"], rounds=1, verbose=False)
        assert "Quebrada_teste" in set(res.errors["metodo"])
        assert res.top(1) == ["Mean"]
    finally:
        _REGISTRY.pop("Quebrada_teste", None)


@pytest.mark.parametrize("kwargs", [{"sample_frac": 0}, {"missing_rate": 1}, {"mechanisms": ["XYZ"]}, {"rounds": 0}])
def test_parametros_invalidos(kwargs):
    with pytest.raises(ValueError):
        run_benchmark(make_synthetic_dataset(n=200), ["x1"], verbose=False, **kwargs)
