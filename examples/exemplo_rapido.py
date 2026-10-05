"""Exemplo mínimo: roda o benchmark na base Adult e grava os relatórios."""
from imputebench import load_adult, run_benchmark

df = load_adult()

result = run_benchmark(
    df,
    target_cols=["age", "hours_per_week", "capital_gain", "capital_loss"],
    sample_frac=0.10,     # usa 10% das linhas
    missing_rate=0.10,    # apaga 10% dos valores de cada coluna-alvo
    rounds=5,
)

print(result.top(3))           # as três melhores técnicas no geral
result.save("resultados")      # relatorio_resultados.html, relatorio_tradeoff.html, CSVs e gráficos
