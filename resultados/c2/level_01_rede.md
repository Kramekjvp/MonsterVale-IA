# Avaliação de melhor_rede.pt em level_01

Modo da rede: decidir no surgimento (C2).

**Veredito (decisão 12): FASE DOMINADA** — gulosa vence com 3★; sorteada tira 3★ em 99% de 100 partidas (mínimo 80%).

| Agente | Partidas | Vitórias | 3★ | Sem perder vidas | Estrelas (média) | Vidas | Onda | Retorno | Minutos (dp) | Ouro sobrando | Chamadas no meio da onda |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rede gulosa | 1 | 100% | 100% | 100% | 3.00 | 20.0 | 12.0 | +2.50 | 3.7 ± 0.0 | 121 | 0.0 |
| rede sorteada | 100 | 100% | 99% | 90% | 2.99 | 19.8 | 12.0 | +2.48 | 3.7 ± 0.2 | 136 | 0.0 |
| rede gulosa, perturbada | 10 | 100% | 100% | 90% | 3.00 | 19.8 | 12.0 | +2.49 | 3.8 ± 0.2 | 136 | 0.0 |
| heurístico | 1 | 100% | 0% | 0% | 2.00 | 15.0 | 12.0 | +1.75 | 7.0 ± 0.0 | 112 | 0.0 |
| **melhor humano** | 1 | 100% | 100% | 100% | 3 | 20 | todas | — | 5.2 | 127 | — |

## Comparação com o melhor humano

| | Vidas | Ouro sobrando | Minutos |
|---|---|---|---|
| rede gulosa | 20 | 121 | 3.7 |
| melhor humano | 20 | 127 | 5.2 |

## Etapa C: comparação com a referência

Referência: `resultados\treinos\f1_s1\rede_1M.pt`

| | Vitórias | 3★ | Vidas | Sem perder vidas | Minutos | Ouro sobrando | Chamadas no meio da onda |
|---|---|---|---|---|---|---|---|
| gulosa, referência | 100% | 100% | 20.0 | — | 7.36 | 116 | — |
| gulosa, nova | 100% | 100% | 20.0 | 100% | 3.74 | 121 | 0.0 |
| sorteada, referência | 100% | 100% | 20.0 | — | 7.34 | 120 | — |
| sorteada, nova | 100% | 99% | 19.8 | 90% | 3.75 | 136 | 0.0 |

Variação do tempo: gulosa -49.2%, sorteada -49.0%.

**Portão: PASSA** — gulosa ok (vence com 3★ e vidas >= referência); sorteada ok (3★ >= 95%, vitórias >= referência − 1 pp).
**Meta C1: CUMPRIDA** — gulosa em 50.8% do tempo da referência (meta: <= 90% e portão).

Partida gulosa exportada: `partida_gulosa.json`.
