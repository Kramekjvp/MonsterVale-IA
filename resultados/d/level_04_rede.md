# Avaliação de rede.pt em level_04

Modo da rede: decidir por ouro (C3).

**Veredito (decisão 12): fase NÃO dominada** — gulosa vence com 3★; sorteada tira 3★ em 72% de 100 partidas (mínimo 80%).

| Agente | Partidas | Vitórias | 3★ | Sem perder vidas | Estrelas (média) | Vidas | Onda | Retorno | Minutos (dp) | Ouro sobrando | Chamadas no meio da onda |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rede gulosa | 1 | 100% | 100% | 100% | 3.00 | 20.0 | 13.0 | +2.50 | 4.8 ± 0.0 | 186 | 12.0 |
| rede sorteada | 100 | 100% | 72% | 70% | 2.70 | 18.4 | 13.0 | +2.27 | 4.9 ± 0.1 | 189 | 12.0 |
| rede gulosa, perturbada | 10 | 30% | 10% | 0% | 0.60 | 3.1 | 10.8 | -0.47 | 3.6 ± 1.3 | 159 | 9.8 |
| heurístico | 1 | 0% | 0% | 0% | 0.00 | 0.0 | 13.0 | -1.08 | 11.1 ± 0.0 | 107 | 0.0 |
| **melhor humano** | 1 | 100% | 100% | 100% | 3 | 20 | todas | — | 10.4 | 78 | — |

## Comparação com o melhor humano

| | Vidas | Ouro sobrando | Minutos |
|---|---|---|---|
| rede gulosa | 20 | 186 | 4.8 |
| melhor humano | 20 | 78 | 10.4 |

## Etapa C: comparação com a referência

Referência: `resultados\treinos\c3_f4\melhor_rede.pt`

| | Vitórias | 3★ | Vidas | Sem perder vidas | Minutos | Ouro sobrando | Chamadas no meio da onda |
|---|---|---|---|---|---|---|---|
| gulosa, referência | 100% | 100% | 20.0 | 100% | 9.92 | 208 | 0.0 |
| gulosa, nova | 100% | 100% | 20.0 | 100% | 4.84 | 186 | 12.0 |
| sorteada, referência | 100% | 98% | 19.9 | 98% | 10.00 | 209 | 0.0 |
| sorteada, nova | 100% | 72% | 18.4 | 70% | 4.86 | 189 | 12.0 |

Variação do tempo: gulosa -51.2%, sorteada -51.4%.

**Portão: FALHA** — gulosa ok (vence com 3★ e vidas >= referência); sorteada não ok (3★ >= 93%, vitórias >= referência − 1 pp).
**Meta C1: não cumprida** — gulosa em 48.8% do tempo da referência (meta: <= 90% e portão).

Partida gulosa exportada: `partida_gulosa.json`.
