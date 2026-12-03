# Avaliação de melhor_rede.pt em level_02

Modo da rede: decidir por ouro (C3).

**Veredito (decisão 12): FASE DOMINADA** — gulosa vence com 3★; sorteada tira 3★ em 94% de 100 partidas (mínimo 80%).

| Agente | Partidas | Vitórias | 3★ | Sem perder vidas | Estrelas (média) | Vidas | Onda | Retorno | Minutos (dp) | Ouro sobrando | Chamadas no meio da onda |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rede gulosa | 1 | 100% | 100% | 100% | 3.00 | 20.0 | 12.0 | +2.50 | 4.0 ± 0.0 | 534 | 3.0 |
| rede sorteada | 100 | 95% | 94% | 94% | 2.83 | 18.8 | 11.9 | +2.30 | 4.0 ± 0.2 | 510 | 3.0 |
| rede gulosa, perturbada | 10 | 70% | 70% | 60% | 2.10 | 13.8 | 11.2 | +1.35 | 3.6 ± 0.9 | 399 | 4.3 |
| heurístico | 1 | 0% | 0% | 0% | 0.00 | 0.0 | 12.0 | -1.08 | 13.1 ± 0.0 | 181 | 0.0 |
| **melhor humano** | 1 | 100% | 100% | 0% | 3 | 19 | todas | — | 6.2 | 43 | — |

## Comparação com o melhor humano

| | Vidas | Ouro sobrando | Minutos |
|---|---|---|---|
| rede gulosa | 20 | 534 | 4.0 |
| melhor humano | 19 | 43 | 6.2 |

## Etapa C: comparação com a referência

Referência: `resultados\treinos\c3_f2\melhor_rede.pt`

| | Vitórias | 3★ | Vidas | Sem perder vidas | Minutos | Ouro sobrando | Chamadas no meio da onda |
|---|---|---|---|---|---|---|---|
| gulosa, referência | 100% | 100% | 20.0 | 100% | 4.31 | 218 | 0.0 |
| gulosa, nova | 100% | 100% | 20.0 | 100% | 4.00 | 534 | 3.0 |
| sorteada, referência | 100% | 96% | 19.6 | 96% | 4.42 | 220 | 0.0 |
| sorteada, nova | 95% | 94% | 18.8 | 94% | 3.98 | 510 | 3.0 |

Variação do tempo: gulosa -7.1%, sorteada -10.0%.

**Portão: FALHA** — gulosa ok (vence com 3★ e vidas >= referência); sorteada não ok (3★ >= 91%, vitórias >= referência − 1 pp).
**Meta C1: não cumprida** — gulosa em 92.9% do tempo da referência (meta: <= 90% e portão).

Partida gulosa exportada: `partida_gulosa.json`.
