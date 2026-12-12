# Avaliação de f2_clone_a.pt em level_02

Modo da rede: decidir por ouro (C3).

**Veredito (decisão 12): FASE DOMINADA** — gulosa vence com 3★; sorteada tira 3★ em 82% de 100 partidas (mínimo 80%).

| Agente | Partidas | Vitórias | 3★ | Sem perder vidas | Estrelas (média) | Vidas | Onda | Retorno | Minutos (dp) | Ouro sobrando | Chamadas no meio da onda |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rede gulosa | 1 | 100% | 100% | 100% | 3.00 | 20.0 | 12.0 | +2.50 | 3.5 ± 0.0 | 338 | 8.0 |
| rede sorteada | 100 | 90% | 82% | 82% | 2.61 | 17.6 | 11.9 | +2.07 | 3.6 ± 0.3 | 319 | 7.4 |
| rede gulosa, perturbada | 10 | 20% | 10% | 10% | 0.40 | 2.8 | 10.3 | -0.67 | 2.5 ± 0.9 | 213 | 7.8 |
| heurístico | 1 | 0% | 0% | 0% | 0.00 | 0.0 | 12.0 | -1.08 | 13.1 ± 0.0 | 181 | 0.0 |
| **melhor humano** | 1 | 100% | 100% | 0% | 3 | 19 | todas | — | 6.2 | 43 | — |

## Comparação com o melhor humano

| | Vidas | Ouro sobrando | Minutos |
|---|---|---|---|
| rede gulosa | 20 | 338 | 3.5 |
| melhor humano | 19 | 43 | 6.2 |

## Etapa C: comparação com a referência

Referência: `resultados\treinos\d_ppo\f2\melhor_rede.pt`

| | Vitórias | 3★ | Vidas | Sem perder vidas | Minutos | Ouro sobrando | Chamadas no meio da onda |
|---|---|---|---|---|---|---|---|
| gulosa, referência | 100% | 100% | 20.0 | 100% | 4.00 | 534 | 3.0 |
| gulosa, nova | 100% | 100% | 20.0 | 100% | 3.49 | 338 | 8.0 |
| sorteada, referência | 95% | 94% | 18.8 | 94% | 3.98 | 510 | 3.0 |
| sorteada, nova | 90% | 82% | 17.6 | 82% | 3.58 | 319 | 7.4 |

Variação do tempo: gulosa -12.8%, sorteada -9.9%.

**Portão: FALHA** — gulosa ok (vence com 3★ e vidas >= referência); sorteada não ok (3★ >= 89%, vitórias >= referência − 1 pp).
**Meta C1: não cumprida** — gulosa em 87.2% do tempo da referência (meta: <= 90% e portão).

Partida gulosa exportada: `partida_gulosa.json`.
