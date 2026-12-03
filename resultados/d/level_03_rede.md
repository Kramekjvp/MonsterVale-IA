# Avaliação de melhor_rede.pt em level_03

Modo da rede: decidir por ouro (C3).

**Veredito (decisão 12): FASE DOMINADA** — gulosa vence com 3★; sorteada tira 3★ em 92% de 100 partidas (mínimo 80%).

| Agente | Partidas | Vitórias | 3★ | Sem perder vidas | Estrelas (média) | Vidas | Onda | Retorno | Minutos (dp) | Ouro sobrando | Chamadas no meio da onda |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rede gulosa | 1 | 100% | 100% | 100% | 3.00 | 20.0 | 12.0 | +2.50 | 3.0 ± 0.0 | 102 | 11.0 |
| rede sorteada | 100 | 93% | 92% | 90% | 2.77 | 18.4 | 12.0 | +2.23 | 3.0 ± 0.0 | 100 | 11.0 |
| rede gulosa, perturbada | 10 | 60% | 0% | 0% | 0.80 | 4.3 | 11.2 | +0.11 | 3.1 ± 0.5 | 89 | 9.6 |
| heurístico | 1 | 100% | 0% | 0% | 2.00 | 12.0 | 12.0 | +1.60 | 7.1 ± 0.0 | 158 | 0.0 |
| **melhor humano** | 1 | 100% | 100% | 100% | 3 | 20 | todas | — | 6.7 | 81 | — |

## Comparação com o melhor humano

| | Vidas | Ouro sobrando | Minutos |
|---|---|---|---|
| rede gulosa | 20 | 102 | 3.0 |
| melhor humano | 20 | 81 | 6.7 |

## Etapa C: comparação com a referência

Referência: `resultados\treinos\c3_f3\melhor_rede.pt`

| | Vitórias | 3★ | Vidas | Sem perder vidas | Minutos | Ouro sobrando | Chamadas no meio da onda |
|---|---|---|---|---|---|---|---|
| gulosa, referência | 100% | 100% | 20.0 | 100% | 5.58 | 186 | 0.0 |
| gulosa, nova | 100% | 100% | 20.0 | 100% | 2.97 | 102 | 11.0 |
| sorteada, referência | 100% | 100% | 20.0 | 97% | 5.92 | 195 | 0.0 |
| sorteada, nova | 93% | 92% | 18.4 | 90% | 2.99 | 100 | 11.0 |

Variação do tempo: gulosa -46.8%, sorteada -49.4%.

**Portão: FALHA** — gulosa ok (vence com 3★ e vidas >= referência); sorteada não ok (3★ >= 95%, vitórias >= referência − 1 pp).
**Meta C1: não cumprida** — gulosa em 53.2% do tempo da referência (meta: <= 90% e portão).

Partida gulosa exportada: `partida_gulosa.json`.
