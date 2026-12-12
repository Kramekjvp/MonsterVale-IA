# Avaliação de f03_clone100.pt em level_03

Modo da rede: decidir por ouro (C3).

**Veredito (decisão 12): fase NÃO dominada** — gulosa vence com 3★; sorteada tira 3★ em 43% de 100 partidas (mínimo 80%).

| Agente | Partidas | Vitórias | 3★ | Sem perder vidas | Estrelas (média) | Vidas | Onda | Retorno | Minutos (dp) | Ouro sobrando | Chamadas no meio da onda |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rede gulosa | 1 | 100% | 100% | 100% | 3.00 | 20.0 | 12.0 | +2.50 | 2.8 ± 0.0 | 102 | 11.0 |
| rede sorteada | 100 | 51% | 43% | 41% | 1.44 | 9.6 | 12.0 | +0.67 | 2.8 ± 0.1 | 107 | 11.0 |
| rede gulosa, perturbada | 10 | 30% | 0% | 0% | 0.60 | 4.4 | 10.5 | -0.36 | 2.6 ± 0.6 | 112 | 9.4 |
| heurístico | 1 | 100% | 0% | 0% | 2.00 | 12.0 | 12.0 | +1.60 | 7.1 ± 0.0 | 158 | 0.0 |
| **melhor humano** | 1 | 100% | 100% | 100% | 3 | 20 | todas | — | 6.7 | 81 | — |

## Comparação com o melhor humano

| | Vidas | Ouro sobrando | Minutos |
|---|---|---|---|
| rede gulosa | 20 | 102 | 2.8 |
| melhor humano | 20 | 81 | 6.7 |

## Etapa C: comparação com a referência

Referência: `resultados\treinos\d_ppo\f3_imit\melhor_rede.pt`

| | Vitórias | 3★ | Vidas | Sem perder vidas | Minutos | Ouro sobrando | Chamadas no meio da onda |
|---|---|---|---|---|---|---|---|
| gulosa, referência | 100% | 100% | 20.0 | 100% | 2.97 | 102 | 11.0 |
| gulosa, nova | 100% | 100% | 20.0 | 100% | 2.83 | 102 | 11.0 |
| sorteada, referência | 93% | 92% | 18.4 | 90% | 2.99 | 100 | 11.0 |
| sorteada, nova | 51% | 43% | 9.6 | 41% | 2.80 | 107 | 11.0 |

Variação do tempo: gulosa -4.6%, sorteada -6.6%.

**Portão: FALHA** — gulosa ok (vence com 3★ e vidas >= referência); sorteada não ok (3★ >= 87%, vitórias >= referência − 1 pp).
**Meta C1: não cumprida** — gulosa em 95.4% do tempo da referência (meta: <= 90% e portão).

Partida gulosa exportada: `partida_gulosa.json`.
