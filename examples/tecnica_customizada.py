"""Como incluir uma técnica própria no benchmark sem alterar o pacote."""
from imputebench import make_synthetic_dataset, register_imputer, run_benchmark


@register_imputer("MedianaPorGrupo", description="Mediana da coluna dentro de cada categoria de 'grupo'.")
def mediana_por_grupo(df, target_cols, ctx, group_col="grupo"):
    # Recebe o DataFrame com faltantes nas colunas-alvo e devolve uma cópia preenchida.
    # `ctx` traz seed, n_jobs e ctx.features(df) (matriz de preditores padrão).
    result = df.copy()
    for col in target_cols:
        by_group = result.groupby(group_col)[col].transform("median")
        result[col] = result[col].fillna(by_group).fillna(result[col].median())
    return result


df = make_synthetic_dataset(n=3000)
result = run_benchmark(
    df,
    target_cols=["x1", "x2"],
    sample_frac=1.0,
    missing_rate=0.2,
    methods=["Mean", "MedianaPorGrupo", "MICE", "PICA"],
    method_params={"MedianaPorGrupo": {"group_col": "grupo"}},
    rounds=3,
)
