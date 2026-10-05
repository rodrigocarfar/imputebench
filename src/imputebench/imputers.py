"""Registro de técnicas de imputação e implementações embutidas.

Toda técnica é uma função ``func(df, target_cols, ctx, **params) -> DataFrame`` que devolve uma cópia
de ``df`` com os valores faltantes das colunas-alvo preenchidos. Para incluir uma técnica nova:

    from imputebench import register_imputer

    @register_imputer("MinhaTecnica")
    def minha_tecnica(df, target_cols, ctx):
        ...
"""
from __future__ import annotations

import importlib
import importlib.util
from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from .features import categorical_columns, feature_matrix, fill_back, numeric_columns, standardize_with_nan
from .pica import pica_impute

# módulo importado -> extra do pip que o instala
EXTRAS = {"lightgbm": "lightgbm", "fancyimpute": "softimpute", "torch": "vae"}


@dataclass(frozen=True)
class ImputeContext:
    """Configuração repassada a todas as técnicas em uma rodada."""

    seed: int = 42
    include_categoricals: bool = True
    max_categories: int = 50
    n_jobs: int = -1

    def features(self, df: pd.DataFrame) -> pd.DataFrame:
        return feature_matrix(df, self.include_categoricals, self.max_categories)


@dataclass(frozen=True)
class ImputerSpec:
    name: str
    func: Callable[..., pd.DataFrame]
    requires: Tuple[str, ...] = ()
    description: str = ""

    @property
    def available(self) -> bool:
        return all(importlib.util.find_spec(module) is not None for module in self.requires)

    def install_hint(self) -> str:
        extras = sorted({EXTRAS.get(module, module) for module in self.requires})
        return f'pip install "imputebench[{",".join(extras)}]"' if extras else ""


_REGISTRY: Dict[str, ImputerSpec] = {}


def register_imputer(name: str, requires: Sequence[str] = (), description: str = "", overwrite: bool = False):
    """Decorator que registra uma técnica para uso em `run_benchmark` e `impute`."""

    def decorator(func):
        if name in _REGISTRY and not overwrite:
            raise ValueError(f"Já existe uma técnica chamada {name!r}; use overwrite=True para substituí-la.")
        _REGISTRY[name] = ImputerSpec(name, func, tuple(requires), description)
        return func

    return decorator


def get_imputer(name: str) -> ImputerSpec:
    try:
        return _REGISTRY[name]
    except KeyError:
        raise ValueError(f"Técnica desconhecida: {name!r}. Registradas: {', '.join(_REGISTRY)}.") from None


def list_methods() -> pd.DataFrame:
    """Tabela com as técnicas registradas, se estão disponíveis e como instalar as que faltam."""
    return pd.DataFrame([
        {
            "metodo": spec.name,
            "disponivel": spec.available,
            "dependencias": ", ".join(spec.requires) or "-",
            "instalar": "" if spec.available else spec.install_hint(),
            "descricao": spec.description,
        }
        for spec in _REGISTRY.values()
    ])


def available_methods() -> List[str]:
    return [name for name, spec in _REGISTRY.items() if spec.available]


def validate_targets(df: pd.DataFrame, target_cols: Sequence[str]) -> None:
    numeric = set(numeric_columns(df))
    for col in target_cols:
        if col not in df.columns:
            raise ValueError(f"Coluna {col!r} não existe no DataFrame.")
        if col not in numeric:
            raise ValueError(f"Coluna-alvo {col!r} precisa ser numérica.")
        if df[col].notna().sum() == 0:
            raise ValueError(f"Coluna-alvo {col!r} não tem valores observados.")


def impute(df: pd.DataFrame, method: str, target_cols: Sequence[str], ctx: ImputeContext = None, **params) -> pd.DataFrame:
    """Aplica uma técnica registrada às colunas-alvo de `df`."""
    target_cols = [target_cols] if isinstance(target_cols, str) else list(target_cols)
    ctx = ctx or ImputeContext()
    validate_targets(df, target_cols)
    spec = get_imputer(method)
    if not spec.available:
        raise ImportError(f"{method} requer {', '.join(spec.requires)}. Instale com: {spec.install_hint()}")
    result = spec.func(df, target_cols, ctx, **params)
    for col in target_cols:
        values = result[col].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"{method} deixou valores faltantes ou infinitos em {col!r}.")
    return result


# ---------------------------------------------------------------------------
# Técnicas embutidas
# ---------------------------------------------------------------------------

@register_imputer("Mean", description="Média observada de cada coluna.")
def _mean(df, target_cols, ctx):
    result = df.copy()
    for col in target_cols:
        result[col] = result[col].fillna(result[col].mean())
    return result


@register_imputer("Median", description="Mediana observada de cada coluna.")
def _median(df, target_cols, ctx):
    result = df.copy()
    for col in target_cols:
        result[col] = result[col].fillna(result[col].median())
    return result


def _scaled_sklearn(df, target_cols, ctx, imputer):
    from sklearn.preprocessing import StandardScaler

    X = ctx.features(df)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(X.to_numpy(dtype=float))
    completed = scaler.inverse_transform(imputer.fit_transform(scaled))
    return fill_back(df, target_cols, completed, X.columns)


@register_imputer("KNN", description="KNNImputer do scikit-learn sobre os dados padronizados.")
def _knn(df, target_cols, ctx, n_neighbors: int = 5):
    from sklearn.impute import KNNImputer

    return _scaled_sklearn(df, target_cols, ctx, KNNImputer(n_neighbors=n_neighbors, keep_empty_features=True))


@register_imputer("MICE", description="IterativeImputer (regressão bayesiana encadeada) do scikit-learn.")
def _mice(df, target_cols, ctx, max_iter: int = 20):
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
    from sklearn.impute import IterativeImputer

    imputer = IterativeImputer(random_state=ctx.seed, max_iter=max_iter, tol=1e-3, keep_empty_features=True)
    return _scaled_sklearn(df, target_cols, ctx, imputer)


register_imputer(
    "PICA",
    description="DPER para média/covariância + esperança condicional em janelas cíclicas (implementação própria).",
)(pica_impute)


def _pmm_draw(donor_predictions, donor_values, query_predictions, k, rng):
    k = min(k, len(donor_predictions))
    draws = np.empty(len(query_predictions), dtype=float)
    for position, prediction in enumerate(query_predictions):
        nearest = np.argpartition(np.abs(donor_predictions - prediction), k - 1)[:k]
        draws[position] = donor_values[rng.choice(nearest)]
    return draws


@register_imputer("PMM", description="MICE com predictive mean matching (regressão linear, ciclos encadeados).")
def _pmm(df, target_cols, ctx, n_cycles: int = 5, k: int = 5):
    from sklearn.linear_model import LinearRegression

    X = ctx.features(df)
    missing = {col: X[col].isna().to_numpy() for col in target_cols}
    X = X.fillna(X.mean())
    rng = np.random.default_rng(ctx.seed)
    for _ in range(n_cycles):
        for target in target_cols:
            m = missing[target]
            if not m.any():
                continue
            features = X.drop(columns=[target])
            y_observed = X.loc[~m, target].to_numpy()
            model = LinearRegression().fit(features.loc[~m], y_observed)
            X.loc[m, target] = _pmm_draw(
                model.predict(features.loc[~m]), y_observed, model.predict(features.loc[m]), k, rng
            )
    return fill_back(df, target_cols, X.to_numpy(), X.columns)


@register_imputer(
    "missRanger",
    description="Árvores encadeadas com PMM nas predições out-of-bag; para quando o erro OOB piora.",
)
def _missranger(df, target_cols, ctx, max_iter: int = 10, n_estimators: int = 100, pmm_k: int = 5):
    from sklearn.ensemble import ExtraTreesRegressor

    X = ctx.features(df)
    missing = {col: X[col].isna().to_numpy() for col in target_cols}
    X = X.fillna(X.mean())
    rng = np.random.default_rng(ctx.seed)
    order = sorted(target_cols, key=lambda col: missing[col].sum())

    previous_error = np.inf
    best = X.copy()
    for iteration in range(max_iter):
        errors = []
        for target in order:
            m = missing[target]
            if not m.any():
                continue
            features = X.drop(columns=[target])
            y_observed = X.loc[~m, target].to_numpy()
            model = ExtraTreesRegressor(
                n_estimators=n_estimators,
                min_samples_leaf=2,
                bootstrap=True,
                oob_score=True,
                random_state=ctx.seed + iteration,
                n_jobs=ctx.n_jobs,
            )
            model.fit(features.loc[~m], y_observed)
            oob = np.asarray(model.oob_prediction_, dtype=float).ravel()
            valid = np.isfinite(oob)
            if not valid.any():
                raise RuntimeError(f"Sem predições out-of-bag para {target!r}.")
            variance = y_observed[valid].var()
            errors.append(np.mean((oob[valid] - y_observed[valid]) ** 2) / variance if variance > 0 else 0.0)
            X.loc[m, target] = _pmm_draw(oob[valid], y_observed[valid], model.predict(features.loc[m]), pmm_k, rng)
        current_error = float(np.mean(errors)) if errors else 0.0
        if current_error >= previous_error:
            X = best
            break
        previous_error = current_error
        best = X.copy()
    return fill_back(df, target_cols, X.to_numpy(), X.columns)


@register_imputer("LightGBM", requires=("lightgbm",), description="Uma passada de LGBMRegressor por coluna-alvo.")
def _lightgbm(df, target_cols, ctx, n_estimators: int = 100, learning_rate: float = 0.05):
    lgb = importlib.import_module("lightgbm")
    data = df[numeric_columns(df)].copy()
    if ctx.include_categoricals:
        kept, _ = categorical_columns(df, ctx.max_categories)
        for col in kept:
            data[col] = df[col].astype("category")

    result = df.copy()
    for col in target_cols:
        missing = data[col].isna()
        if not missing.any():
            continue
        feature_cols = [candidate for candidate in data.columns if candidate != col]
        model = lgb.LGBMRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            num_leaves=31,
            random_state=ctx.seed,
            n_jobs=ctx.n_jobs,
            verbosity=-1,
        )
        model.fit(data.loc[~missing, feature_cols], data.loc[~missing, col].astype(float))
        result.loc[missing, col] = model.predict(data.loc[missing, feature_cols])
    return result


def _patch_fancyimpute() -> None:
    """fancyimpute chama check_array(force_all_finite=...); o scikit-learn atual espera ensure_all_finite."""
    from sklearn.utils import validation

    if not getattr(validation.check_array, "_imputebench_compat", False):
        original = validation.check_array

        def compat_check_array(*args, force_all_finite=None, **kwargs):
            if force_all_finite is not None and "ensure_all_finite" not in kwargs:
                kwargs["ensure_all_finite"] = force_all_finite
            return original(*args, **kwargs)

        compat_check_array._imputebench_compat = True
        validation.check_array = compat_check_array
    for name in ("fancyimpute.soft_impute", "fancyimpute.solver"):
        try:
            importlib.import_module(name).check_array = validation.check_array
        except ImportError:
            pass


@register_imputer("SoftImpute", requires=("fancyimpute",), description="Completamento de matriz de posto baixo.")
def _softimpute(df, target_cols, ctx, max_iters: int = 100):
    _patch_fancyimpute()
    SoftImpute = importlib.import_module("fancyimpute").SoftImpute
    X = ctx.features(df)
    normalized, means, scales = standardize_with_nan(X.to_numpy(dtype=float))
    completed = SoftImpute(max_iters=max_iters, convergence_threshold=1e-3, verbose=False).fit_transform(normalized)
    return fill_back(df, target_cols, completed * scales + means, X.columns)


@register_imputer("VAE", requires=("torch",), description="Autoencoder variacional treinado com minibatches.")
def _vae(
    df,
    target_cols,
    ctx,
    epochs: int = 200,
    batch_size: int = 256,
    latent_dim: int = 8,
    hidden_dim: int = 64,
    learning_rate: float = 1e-3,
    kl_weight: float = 0.01,
):
    import torch
    from torch import nn

    X = ctx.features(df)
    values = X.to_numpy(dtype=np.float32)
    observed_mask = np.isfinite(values)
    if observed_mask.all():
        return df.copy()
    normalized, means, scales = standardize_with_nan(values)
    normalized = np.where(observed_mask, normalized, 0.0).astype(np.float32)
    feature_count = values.shape[1]

    class VariationalAutoencoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = nn.Sequential(nn.Linear(feature_count * 2, hidden_dim), nn.ReLU())
            self.mean_layer = nn.Linear(hidden_dim, latent_dim)
            self.log_variance_layer = nn.Linear(hidden_dim, latent_dim)
            self.decoder = nn.Sequential(
                nn.Linear(latent_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, feature_count)
            )

        def forward(self, batch):
            encoded = self.encoder(batch)
            latent_mean = self.mean_layer(encoded)
            log_variance = self.log_variance_layer(encoded).clamp(-10, 10)
            latent = latent_mean + torch.randn_like(latent_mean) * torch.exp(0.5 * log_variance)
            return self.decoder(latent), latent_mean, log_variance

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(ctx.seed)
        targets = torch.from_numpy(normalized)
        observed = torch.from_numpy(observed_mask.astype(np.float32))
        inputs = torch.cat([targets, observed], dim=1)
        model = VariationalAutoencoder()
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        generator = torch.Generator().manual_seed(ctx.seed)

        model.train()
        for _ in range(epochs):
            permutation = torch.randperm(len(inputs), generator=generator)
            for start in range(0, len(inputs), batch_size):
                index = permutation[start:start + batch_size]
                reconstructed, latent_mean, log_variance = model(inputs[index])
                batch_observed = observed[index]
                reconstruction_loss = (
                    ((reconstructed - targets[index]) ** 2) * batch_observed
                ).sum() / batch_observed.sum().clamp_min(1.0)
                kl_loss = -0.5 * torch.mean(1 + log_variance - latent_mean.pow(2) - log_variance.exp())
                loss = reconstruction_loss + kl_weight * kl_loss
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        model.eval()
        with torch.no_grad():
            reconstructed = model.decoder(model.mean_layer(model.encoder(inputs))).numpy()

    return fill_back(df, target_cols, reconstructed * scales + means, X.columns)
