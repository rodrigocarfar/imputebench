import numpy as np
import pandas as pd

from imputebench import ImputeContext, impute
from imputebench.pica import conditional_expectation, dper_estimate, pica_impute


def _gaussian(n=3000, p=6, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(p, 3))
    cov = a @ a.T + 0.5 * np.eye(p)
    d = np.sqrt(np.diag(cov))
    cov /= np.outer(d, d)
    return rng.multivariate_normal(np.zeros(p), cov, n), cov


def test_dper_sem_faltantes_e_a_covariancia_amostral():
    X, _ = _gaussian()
    _, cov = dper_estimate(X)
    np.testing.assert_allclose(cov, np.cov(X.T, bias=True), atol=1e-10)


def test_dper_melhor_que_pares_completos():
    X, true_cov = _gaussian()
    rng = np.random.default_rng(1)
    Xm = X.copy()
    Xm[rng.random(X.shape) < 0.4] = np.nan
    _, cov = dper_estimate(Xm)
    pairwise = pd.DataFrame(Xm).cov(ddof=0).to_numpy()
    assert np.abs(cov - true_cov).max() <= np.abs(pairwise - true_cov).max()


def test_janela_inteira_igual_ao_dpei():
    X, _ = _gaussian(n=800)
    rng = np.random.default_rng(2)
    df = pd.DataFrame(X, columns=[f"v{i}" for i in range(X.shape[1])]).mask(rng.random(X.shape) < 0.3)
    ctx = ImputeContext(include_categoricals=False)
    full = pica_impute(df, list(df.columns), ctx, window_fraction=1.0).to_numpy()
    Z = df.to_numpy()
    means, scales = np.nanmean(Z, axis=0), np.nanstd(Z, axis=0)
    mu, cov = dper_estimate((Z - means) / scales)
    direct = conditional_expectation((Z - means) / scales, mu, cov) * scales + means
    np.testing.assert_allclose(full, direct, atol=1e-10)


def test_pica_supera_media_em_dados_correlacionados():
    X, _ = _gaussian()
    rng = np.random.default_rng(3)
    df = pd.DataFrame(X, columns=[f"v{i}" for i in range(X.shape[1])])
    mask = rng.random(X.shape) < 0.3
    masked = df.mask(mask)
    ctx = ImputeContext(include_categoricals=False)
    cols = list(df.columns)

    def rmse(method):
        return np.sqrt(np.mean((impute(masked, method, cols, ctx).to_numpy()[mask] - X[mask]) ** 2))

    assert rmse("PICA") < rmse("Mean")
