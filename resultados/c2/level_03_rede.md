# Avaliação de melhor_rede.pt em level_03

Modo da rede: decidir por ouro (C3).

**Veredito (decisão 12): FASE DOMINADA** — gulosa vence com 3★; sorteada tira 3★ em 100% de 100 partidas (mínimo 80%).

| Agente | Partidas | Vitórias | 3★ | Sem perder vidas | Estrelas (média) | Vidas | Onda | Retorno | Minutos (dp) | Ouro sobrando | Chamadas no meio da onda |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rede gulosa | 1 | 100% | 100% | 100% | 3.00 | 20.0 | 12.0 | +2.50 | 5.6 ± 0.0 | 186 | 0.0 |
| rede sorteada | 100 | 100% | 100% | 97% | 3.00 | 20.0 | 12.0 | +2.50 | 5.9 ± 0.4 | 195 | 0.0 |
| rede gulosa, perturbada | 10 | 100% | 70% | 60% | 2.60 | 17.7 | 12.0 | +2.18 | 6.1 ± 0.2 | 204 | 0.0 |
| heurístico | 1 | 100% | 0% | 0% | 2.00 | 12.0 | 12.0 | +1.60 | 7.1 ± 0.0 | 158 | 0.0 |
| **melhor humano** | 1 | 100% | 100% | 100% | 3 | 20 | todas | — | 6.7 | 81 | — |

## Comparação com o melhor humano

| | Vidas | Ouro sobrando | Minutos |
|---|---|---|---|
| rede gulosa | 20 | 186 | 5.6 |
| melhor humano | 20 | 81 | 6.7 |

## Etapa C: comparação com a referência

Referência: `resultados\treinos\f3_imitacao_ppo\rede.pt`

| | Vitórias | 3★ | Vidas | Sem perder vidas | Minutos | Ouro sobrando | Chamadas no meio da onda |
|---|---|---|---|---|---|---|---|
| gulosa, referência | 100% | 100% | 20.0 | — | 6.35 | 162 | — |
| gulosa, nova | 100% | 100% | 20.0 | 100% | 5.58 | 186 | 0.0 |
| sorteada, referência | 98% | 96% | 19.2 | — | 6.38 | 171 | — |
| sorteada, nova | 100% | 100% | 20.0 | 97% | 5.92 | 195 | 0.0 |

Variação do tempo: gulosa -12.0%, sorteada -7.2%.

**Portão: PASSA** — gulosa ok (vence com 3★ e vidas >= referência); sorteada ok (3★ >= 91%, vitórias >= referência − 1 pp).
**Meta C1: CUMPRIDA** — gulosa em 88.0% do tempo da referência (meta: <= 90% e portão).

Partida gulosa exportada: `partida_gulosa.json`.
