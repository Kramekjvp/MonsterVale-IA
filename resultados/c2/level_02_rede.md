# Avaliação de melhor_rede.pt em level_02

Modo da rede: decidir por ouro (C3).

**Veredito (decisão 12): FASE DOMINADA** — gulosa vence com 3★; sorteada tira 3★ em 96% de 100 partidas (mínimo 80%).

| Agente | Partidas | Vitórias | 3★ | Sem perder vidas | Estrelas (média) | Vidas | Onda | Retorno | Minutos (dp) | Ouro sobrando | Chamadas no meio da onda |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rede gulosa | 1 | 100% | 100% | 100% | 3.00 | 20.0 | 12.0 | +2.50 | 4.3 ± 0.0 | 218 | 0.0 |
| rede sorteada | 100 | 100% | 96% | 96% | 2.93 | 19.6 | 12.0 | +2.44 | 4.4 ± 0.2 | 220 | 0.0 |
| rede gulosa, perturbada | 10 | 100% | 40% | 20% | 2.40 | 16.0 | 12.0 | +2.00 | 5.1 ± 0.6 | 237 | 0.0 |
| heurístico | 1 | 0% | 0% | 0% | 0.00 | 0.0 | 12.0 | -1.08 | 13.1 ± 0.0 | 181 | 0.0 |
| **melhor humano** | 1 | 100% | 100% | 0% | 3 | 19 | todas | — | 6.2 | 43 | — |

## Comparação com o melhor humano

| | Vidas | Ouro sobrando | Minutos |
|---|---|---|---|
| rede gulosa | 20 | 218 | 4.3 |
| melhor humano | 19 | 43 | 6.2 |

## Etapa C: comparação com a referência

Referência: `resultados\treinos\f2_imitacao_ppo\rede.pt`

| | Vitórias | 3★ | Vidas | Sem perder vidas | Minutos | Ouro sobrando | Chamadas no meio da onda |
|---|---|---|---|---|---|---|---|
| gulosa, referência | 100% | 100% | 18.0 | — | 5.57 | 273 | — |
| gulosa, nova | 100% | 100% | 20.0 | 100% | 4.31 | 218 | 0.0 |
| sorteada, referência | 99% | 97% | 17.7 | — | 5.55 | 273 | — |
| sorteada, nova | 100% | 96% | 19.6 | 96% | 4.42 | 220 | 0.0 |

Variação do tempo: gulosa -22.7%, sorteada -20.4%.

**Portão: PASSA** — gulosa ok (vence com 3★ e vidas >= referência); sorteada ok (3★ >= 92%, vitórias >= referência − 1 pp).
**Meta C1: CUMPRIDA** — gulosa em 77.3% do tempo da referência (meta: <= 90% e portão).

Partida gulosa exportada: `partida_gulosa.json`.
