"""Linha de comando: python -m imputebench dados.csv --targets col_a col_b --sample-frac 0.1 --missing-rate 0.2"""
from __future__ import annotations

import argparse
from typing import List, Optional

import pandas as pd

from .benchmark import run_benchmark
from .datasets import load_adult
from .imputers import list_methods
from .missingness import MECHANISMS


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(prog="imputebench", description="Benchmark de técnicas de imputação.")
    parser.add_argument("input", nargs="?", help='arquivo CSV ou "adult" para a base Adult do UCI')
    parser.add_argument("--targets", nargs="+", help="colunas onde os faltantes serão simulados")
    parser.add_argument("--sample-frac", type=float, default=1.0, help="fração das linhas usada (padrão: 1.0)")
    parser.add_argument("--missing-rate", type=float, default=0.10, help="fração de faltantes (padrão: 0.10)")
    parser.add_argument("--mechanisms", nargs="+", default=list(MECHANISMS), choices=list(MECHANISMS))
    parser.add_argument("--methods", nargs="+", default=None, help="técnicas (padrão: todas as instaladas)")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sep", default=",", help="separador do CSV")
    parser.add_argument("--no-categoricals", action="store_true", help="não usar categóricas como preditoras")
    parser.add_argument("--out", default="resultados_imputacao", help="pasta de saída")
    parser.add_argument("--list-methods", action="store_true", help="lista as técnicas e sai")
    args = parser.parse_args(argv)

    if args.list_methods:
        print(list_methods().to_string(index=False))
        return
    if not args.input or not args.targets:
        parser.error("informe o arquivo de entrada e --targets")

    df = load_adult() if args.input == "adult" else pd.read_csv(args.input, sep=args.sep)
    result = run_benchmark(
        df, args.targets, sample_frac=args.sample_frac, missing_rate=args.missing_rate,
        mechanisms=args.mechanisms, methods=args.methods, rounds=args.rounds, seed=args.seed,
        include_categoricals=not args.no_categoricals,
    )
    paths = result.save(args.out)
    print(f"\nRelatórios: {paths['relatorio_resultados']}\n            {paths['relatorio_tradeoff']}")


if __name__ == "__main__":
    main()
