import numpy as np
import pytest

from imputebench import make_synthetic_dataset, simulate_missingness
from imputebench.missingness import choose_mar_surrogate

TARGETS = ["x1", "x2", "gasto"]


@pytest.mark.parametrize("mechanism", ["MCAR", "MAR", "MNAR"])
def test_taxa_realizada_proxima_da_pedida(mechanism):
    df = make_synthetic_dataset(n=4000)
    _, masks = simulate_missingness(df, TARGETS, 0.2, mechanism, seed=1)
    for mask in masks.values():
        assert abs(mask.mean() - 0.2) < 0.03


def test_mnar_apaga_valores_maiores():
    df = make_synthetic_dataset(n=4000)
    _, masks = simulate_missingness(df, ["x1"], 0.2, "MNAR", seed=1)
    assert df.loc[masks["x1"], "x1"].mean() > df.loc[~masks["x1"], "x1"].mean()


def test_mascaras_reprodutiveis_e_so_nos_alvos():
    df = make_synthetic_dataset(n=500)
    masked_a, masks_a = simulate_missingness(df, TARGETS, 0.1, "MCAR", seed=7)
    _, masks_b = simulate_missingness(df, TARGETS, 0.1, "MCAR", seed=7)
    for col in TARGETS:
        np.testing.assert_array_equal(masks_a[col], masks_b[col])
        assert masked_a[col].isna().sum() == masks_a[col].sum()
    assert masked_a["x3"].equals(df["x3"])


def test_substituta_do_mar_fica_fora_dos_alvos():
    df = make_synthetic_dataset(n=500)
    surrogate = choose_mar_surrogate(df, TARGETS)
    assert surrogate not in TARGETS and df[surrogate].notna().all()


def test_parametros_invalidos():
    df = make_synthetic_dataset(n=200)
    with pytest.raises(ValueError):
        simulate_missingness(df, TARGETS, 1.2, "MCAR")
    with pytest.raises(ValueError):
        simulate_missingness(df, TARGETS, 0.1, "XYZ")
