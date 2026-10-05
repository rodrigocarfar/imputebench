import numpy as np

from imputebench.metrics import compute_metrics


def test_metricas_basicas():
    m = compute_metrics(np.array([10.0, 20.0, 30.0]), np.array([11.0, 18.0, 29.0]), scale=10.0)
    assert np.isclose(m["MAE"], 4 / 3)
    assert np.isclose(m["MSE"], 2.0)
    assert np.isclose(m["NRMSE"], np.sqrt(2.0) / 10)


def test_zeros_verdadeiros_nao_quebram_mape():
    m = compute_metrics(np.array([0.0, 0.0]), np.array([1.0, 2.0]), scale=1.0)
    assert np.isnan(m["MAPE"]) and m["sMAPE"] == 200.0
