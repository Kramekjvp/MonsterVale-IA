# Avaliação de melhor_rede.pt em level_04

Modo da rede: decidir por ouro (C3).

**Veredito (decisão 12): FASE DOMINADA** — gulosa vence com 3★; sorteada tira 3★ em 98% de 100 partidas (mínimo 80%).

| Agente | Partidas | Vitórias | 3★ | Sem perder vidas | Estrelas (média) | Vidas | Onda | Retorno | Minutos (dp) | Ouro sobrando | Chamadas no meio da onda |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rede gulosa | 1 | 100% | 100% | 100% | 3.00 | 20.0 | 13.0 | +2.50 | 9.9 ± 0.0 | 208 | 0.0 |
| rede sorteada | 100 | 100% | 98% | 98% | 2.98 | 19.9 | 13.0 | +2.49 | 10.0 ± 0.2 | 209 | 0.0 |
| rede gulosa, perturbada | 10 | 100% | 50% | 20% | 2.50 | 16.4 | 13.0 | +2.07 | 10.1 ± 0.2 | 254 | 0.0 |
| heurístico | 1 | 0% | 0% | 0% | 0.00 | 0.0 | 13.0 | -1.08 | 11.1 ± 0.0 | 107 | 0.0 |
| **melhor humano** | 1 | 100% | 100% | 100% | 3 | 20 | todas | — | 10.4 | 78 | — |

## Comparação com o melhor humano

| | Vidas | Ouro sobrando | Minutos |
|---|---|---|---|
| rede gulosa | 20 | 208 | 9.9 |
| melhor humano | 20 | 78 | 10.4 |

## Etapa C: comparação com a referência

Referência: `resultados\treinos\f4_imitacao_ppo\rede.pt`

| | Vitórias | 3★ | Vidas | Sem perder vidas | Minutos | Ouro sobrando | Chamadas no meio da onda |
|---|---|---|---|---|---|---|---|
| gulosa, referência | 100% | 100% | 20.0 | — | 10.22 | 258 | — |
| gulosa, nova | 100% | 100% | 20.0 | 100% | 9.92 | 208 | 0.0 |
| sorteada, referência | 100% | 95% | 19.8 | — | 10.24 | 258 | — |
| sorteada, nova | 100% | 98% | 19.9 | 98% | 10.00 | 209 | 0.0 |

Variação do tempo: gulosa -2.9%, sorteada -2.3%.

**Portão: PASSA** — gulosa ok (vence com 3★ e vidas >= referência); sorteada ok (3★ >= 90%, vitórias >= referência − 1 pp).
**Meta C1: não cumprida** — gulosa em 97.1% do tempo da referência (meta: <= 90% e portão).

Partida gulosa exportada: `partida_gulosa.json`.
