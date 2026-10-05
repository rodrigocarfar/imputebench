"""imputebench: benchmark de técnicas de imputação com ranking e análise de trade-off tempo × acurácia.

Uso mínimo:

    from imputebench import run_benchmark
    result = run_benchmark(df, ["col_a", "col_b"], sample_frac=0.1, missing_rate=0.2)
    result.save("resultados")
"""
from .benchmark import BenchmarkResult, run_benchmark
from .datasets import load_adult, make_synthetic_dataset
from .imputers import ImputeContext, available_methods, impute, list_methods, register_imputer
from .missingness import MECHANISMS, simulate_missingness

__version__ = "0.1.0"

__all__ = [
    "BenchmarkResult",
    "ImputeContext",
    "MECHANISMS",
    "available_methods",
    "impute",
    "list_methods",
    "load_adult",
    "make_synthetic_dataset",
    "register_imputer",
    "run_benchmark",
    "simulate_missingness",
]
