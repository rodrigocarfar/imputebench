"""Bases de exemplo: Adult (UCI) e um conjunto sintético para testes e demonstrações."""
from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd

ADULT_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
ADULT_COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education_num", "marital_status", "occupation",
    "relationship", "race", "sex", "capital_gain", "capital_loss", "hours_per_week", "native_country", "income",
]


def load_adult(path: Optional[Union[str, Path]] = None, cache_dir: Optional[Union[str, Path]] = None) -> pd.DataFrame:
    """Carrega o Adult do UCI (baixa e guarda em cache na primeira vez).

    O arquivo tem um espaço após cada vírgula (o faltante aparece como " ?"); `skipinitialspace`
    faz o "?" virar NaN e remove o espaço das categorias.
    """
    if path is None:
        cache = Path(cache_dir) if cache_dir else Path.home() / ".cache" / "imputebench"
        cache.mkdir(parents=True, exist_ok=True)
        path = cache / "adult.data"
        if not path.exists():
            temporary = path.with_suffix(".tmp")
            with urllib.request.urlopen(ADULT_URL, timeout=60) as response:
                temporary.write_bytes(response.read())
            temporary.replace(path)
    return pd.read_csv(path, header=None, names=ADULT_COLUMNS, na_values="?", skipinitialspace=True)


def make_synthetic_dataset(n: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Base sintética com numéricas correlacionadas, uma assimétrica com excesso de zeros e categóricas."""
    rng = np.random.default_rng(seed)
    latent = rng.normal(size=n)
    group = rng.choice(["A", "B", "C"], size=n, p=[0.5, 0.3, 0.2])
    shift = pd.Series(group).map({"A": 0.0, "B": 0.8, "C": -0.6}).to_numpy()
    x1 = 50 + 10 * (0.8 * latent + 0.6 * rng.normal(size=n)) + 5 * shift
    x2 = 20 + 4 * (0.6 * latent + 0.8 * rng.normal(size=n))
    x3 = 100 + 30 * (0.5 * latent + 0.5 * shift + 0.7 * rng.normal(size=n))
    spend = np.where(rng.random(n) < 0.25 + 0.15 * (latent > 0), rng.lognormal(6 + 0.5 * latent, 0.6), 0.0)
    region = rng.choice(["norte", "sul", "leste", "oeste"], size=n)
    region = np.where(rng.random(n) < 0.05, None, region)
    return pd.DataFrame({
        "x1": x1.round(2), "x2": x2.round(2), "x3": x3.round(2), "gasto": spend.round(2),
        "auxiliar": (latent + 0.3 * rng.normal(size=n)).round(3), "grupo": group, "regiao": region,
    })
