import numpy as np
import pytest

from imputebench import ImputeContext, available_methods, impute, list_methods, make_synthetic_dataset, register_imputer
from imputebench import simulate_missingness
from imputebench.imputers import _REGISTRY

TARGETS = ["x1", "x2", "gasto"]


@pytest.mark.parametrize("method", available_methods())
def test_tecnicas_disponiveis_preenchem_os_alvos(method):
    df = make_synthetic_dataset(n=400)
    masked, masks = simulate_missingness(df, TARGETS, 0.15, "MCAR", seed=3)
    result = impute(masked, method, TARGETS, ImputeContext(seed=3, n_jobs=1))
    for col in TARGETS:
        assert result[col].notna().all()
        # valores observados não são alterados
        np.testing.assert_allclose(result.loc[~masks[col], col], masked.loc[~masks[col], col])


def test_lista_de_tecnicas():
    table = list_methods()
    assert {"Mean", "MICE", "PICA"} <= set(table["metodo"])


def test_registro_de_tecnica_customizada():
    @register_imputer("Zero_teste")
    def zero(df, target_cols, ctx):
        out = df.copy()
        out[target_cols] = out[target_cols].fillna(0.0)
        return out

    try:
        df = make_synthetic_dataset(n=100)
        masked, _ = simulate_missingness(df, ["x1"], 0.2, "MCAR")
        assert impute(masked, "Zero_teste", ["x1"])["x1"].notna().all()
        with pytest.raises(ValueError):
            register_imputer("Zero_teste")(zero)
    finally:
        _REGISTRY.pop("Zero_teste", None)


def test_alvo_nao_numerico_falha():
    df = make_synthetic_dataset(n=100)
    with pytest.raises(ValueError):
        impute(df, "Mean", ["grupo"])
