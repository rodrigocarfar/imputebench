# imputebench

Benchmark de técnicas de imputação para dados tabulares. Você informa o DataFrame, as colunas onde os faltantes serão simulados, a fração da base a usar e o percentual de faltantes. O pacote então:

1. apaga valores das colunas escolhidas sob três mecanismos (MCAR, MAR e MNAR);
2. aplica todas as técnicas instaladas, em várias rodadas;
3. compara os valores imputados com os verdadeiros e ranqueia as técnicas;
4. gera dois relatórios HTML: **resultados** (ranking e métricas) e **trade-off entre tempo de processamento e acurácia**.

## Instalação

```bash
pip install "imputebench @ git+https://github.com/SEU_USUARIO/imputebench.git"

# com as técnicas opcionais (LightGBM, SoftImpute e VAE):
pip install "imputebench[all] @ git+https://github.com/SEU_USUARIO/imputebench.git"
```

Requer Python 3.9 ou mais recente.

## Uso rápido

```python
import pandas as pd
from imputebench import run_benchmark

df = pd.read_csv("meus_dados.csv")

result = run_benchmark(
    df,
    target_cols=["renda", "idade", "horas"],  # onde os faltantes serão simulados
    sample_frac=0.20,                         # usa 20% das linhas
    missing_rate=0.15,                        # apaga 15% dos valores de cada coluna-alvo
)

result.top(3)              # as três melhores técnicas no geral
result.best_methods        # melhor técnica, mais rápida e melhor equilíbrio, por cenário
result.save("resultados")  # relatórios HTML, CSVs e gráficos
```

No Jupyter, deixar `result` como última linha da célula mostra um resumo. O mesmo resumo aparece no terminal com `print(result)`.

Pela linha de comando:

```bash
imputebench meus_dados.csv --targets renda idade horas --sample-frac 0.2 --missing-rate 0.15 --out resultados
imputebench --list-methods
```

Os exemplos em [`examples/`](examples/) rodam a base Adult do UCI (`load_adult()`) e mostram como incluir uma técnica própria.

## Parâmetros de `run_benchmark`

| Parâmetro | Padrão | Descrição |
|---|---|---|
| `df` | – | DataFrame de entrada. As colunas que não são alvo entram como preditoras. |
| `target_cols` | – | Colunas numéricas onde os faltantes serão simulados e imputados. |
| `sample_frac` | `1.0` | Fração das linhas usada, amostrada com `seed`. |
| `missing_rate` | `0.10` | Fração de valores apagados em cada coluna-alvo. |
| `mechanisms` | `("MCAR", "MAR", "MNAR")` | Cenários de ausência a simular. |
| `methods` | todas as instaladas | Técnicas a comparar; veja `list_methods()`. |
| `rounds` | `5` | Rodadas independentes por técnica e cenário. Use 2 ou mais para ter desvio-padrão. |
| `seed` | `42` | Semente da amostra, das máscaras e das técnicas estocásticas. |
| `mar_surrogate` | automática | Coluna que condiciona o MAR. Por padrão, a numérica completa (fora dos alvos) mais associada aos alvos. |
| `include_categoricals` | `True` | Usa as categóricas (em one-hot) como preditoras em todas as técnicas. |
| `max_categories` | `50` | Categóricas com mais níveis que isso são ignoradas como preditoras. |
| `primary_metric` | `"NRMSE"` | Métrica usada no ranking. |
| `tradeoff_tolerance` | `0.02` | Folga de erro do "melhor equilíbrio" no trade-off (0,02 = 2%). |
| `method_params` | `None` | Parâmetros por técnica, ex.: `{"KNN": {"n_neighbors": 10}}`. |
| `n_jobs` | `-1` | Paralelismo das técnicas que o suportam. Afeta os tempos medidos. |
| `checkpoint_path` | `None` | CSV onde os resultados parciais são gravados durante a execução. |

Linhas com faltantes reais nas colunas-alvo são descartadas, porque não há valor verdadeiro para comparar. As técnicas preenchem normalmente os faltantes reais das colunas preditoras.

## O que é gerado

`result.save("pasta")` grava:

| Arquivo | Conteúdo |
|---|---|
| `relatorio_resultados.html` | Ranking geral e por cenário, gráfico e tabela de NRMSE por coluna, configuração. |
| `relatorio_tradeoff.html` | Tempo × acurácia por cenário, fronteira de Pareto, técnica mais precisa, mais rápida e de melhor equilíbrio. |
| `ranking_geral.csv`, `ranking_por_cenario.csv` | Posições e posto médio. |
| `tradeoff_tempo_acuracia.csv` | Tempo médio, NRMSE médio, ganho sobre a média, Pareto e destaques. |
| `metricas_resumo.csv` | Todas as métricas por cenário, técnica e coluna, com desvio-padrão e IC 95%. |
| `resultados_por_rodada.csv` | Valores brutos de cada rodada. |
| `erros.csv` | Técnicas que falharam ou não estão instaladas. |
| `*.png` | Os gráficos dos relatórios. |

Os relatórios são arquivos HTML únicos, com os gráficos embutidos: dá para abrir no navegador ou enviar por e-mail.

## Técnicas incluídas

| Técnica | Instalação | Descrição |
|---|---|---|
| Mean, Median | núcleo | Média ou mediana observada. |
| KNN | núcleo | `KNNImputer` do scikit-learn sobre dados padronizados. |
| MICE | núcleo | `IterativeImputer` (regressão bayesiana encadeada). |
| PICA | núcleo | DPER para média e covariância + esperança condicional em janelas cíclicas (ver nota abaixo). |
| PMM | núcleo | MICE com *predictive mean matching*. |
| missRanger | núcleo | Árvores encadeadas com PMM nas predições out-of-bag (inspirado no pacote R, não é ele). |
| LightGBM | `[lightgbm]` | Uma passada de `LGBMRegressor` por coluna-alvo. |
| SoftImpute | `[softimpute]` | Completamento de matriz de posto baixo (`fancyimpute`). |
| VAE | `[vae]` | Autoencoder variacional em PyTorch. |

Técnicas não instaladas são puladas automaticamente, com aviso.

### Incluir uma técnica própria

```python
from imputebench import register_imputer, run_benchmark

@register_imputer("MinhaTecnica")
def minha_tecnica(df, target_cols, ctx, alpha=1.0):
    result = df.copy()
    # ... preencha os NaN de result[target_cols] ...
    return result

run_benchmark(df, ["a", "b"], methods=["Mean", "MICE", "MinhaTecnica"],
              method_params={"MinhaTecnica": {"alpha": 0.5}})
```

`ctx` traz `seed`, `n_jobs` e `ctx.features(df)`, a mesma matriz de preditores usada pelas técnicas embutidas. Veja [`examples/tecnica_customizada.py`](examples/tecnica_customizada.py).

## Metodologia

**Missingness.** No MCAR, cada valor é apagado com a mesma probabilidade. No MAR, a probabilidade depende de outra coluna, sempre observada. No MNAR, depende do próprio valor (valores maiores somem mais). No MAR e no MNAR, a probabilidade é uma logística sobre os postos padronizados, com o intercepto calibrado para que a taxa seja exatamente `missing_rate`. Assim, os cenários são comparáveis.

**Métricas.** Todas são calculadas só nos valores apagados, coluna a coluna. A métrica principal é o **NRMSE** (RMSE dividido pelo desvio-padrão da coluna), que não tem unidade e permite comparar colunas de escalas diferentes. MAE, MSE, RMSE, R², MAPE, sMAPE e MdAPE também ficam em `metricas_resumo.csv`. Em colunas com muitos zeros, MAPE e MdAPE descartam esses casos, e o sMAPE vale 200% sempre que um zero é imputado como diferente de zero.

**Ranking.** Em cada cenário e coluna, as técnicas recebem um posto pela métrica principal. A nota no cenário é a média dos postos entre as colunas, e a nota geral é a média entre os cenários. Só entram técnicas que completaram todas as rodadas. Todas as técnicas são avaliadas nas mesmas máscaras em cada rodada (comparação pareada).

**Trade-off.** O tempo medido é só o da imputação, na média das rodadas. Uma técnica está na **fronteira de Pareto** quando nenhuma outra é, ao mesmo tempo, mais rápida e mais precisa. O **melhor equilíbrio** é a técnica mais rápida cujo NRMSE fica até `tradeoff_tolerance` acima do menor. Os tempos dependem do hardware e de `n_jobs`, então compare técnicas dentro do mesmo relatório.

**Leitura dos resultados.** Técnicas que sorteiam valores observados (PMM, missRanger) preservam melhor a distribuição, mas têm erro quadrático maior por construção. Técnicas que preveem a média condicional (MICE, PICA) tendem a ganhar no NRMSE.

### Nota sobre o PICA

O PICA foi proposto por Vo et al., *PICA: Interpretable imputation for randomly missing data*, Information Sciences 749 (2026), e usa o DPER de Nguyen et al., Knowledge-Based Systems 240 (2022). Não há código oficial dos autores. Esta é uma implementação própria, a partir da descrição publicada:

- a covariância de cada par vem da raiz da cúbica de máxima verossimilhança, com médias e variâncias fixas nos valores observados;
- a matriz é projetada para semidefinida positiva;
- a imputação usa a esperança condicional da normal multivariada em janelas cíclicas de variáveis, com média das imputações.

O tamanho das janelas (`window_fraction=0.75`) e a ordem das variáveis (a ordem das colunas) são escolhas desta implementação. Para mudar: `method_params={"PICA": {"window_fraction": 1.0}}` (1,0 = DPEI puro). O artigo apresenta o método para MCAR e supõe dados aproximadamente normais.

## Desenvolvimento

```bash
git clone https://github.com/SEU_USUARIO/imputebench.git
cd imputebench
pip install -e ".[dev]"
pytest
```

Estrutura:

```
src/imputebench/
  benchmark.py    run_benchmark e BenchmarkResult
  imputers.py     registro de técnicas e implementações
  pica.py         PICA / DPER
  missingness.py  simulação de MCAR, MAR e MNAR
  metrics.py      métricas
  analysis.py     resumo, ranking e trade-off
  reports.py      gráficos e relatórios HTML
  datasets.py     load_adult e base sintética
  __main__.py     linha de comando
tests/            testes (pytest)
examples/         notebook e scripts de exemplo
```
