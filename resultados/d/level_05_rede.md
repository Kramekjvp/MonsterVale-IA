# Avaliação de rede.pt em level_05

Modo da rede: decidir por ouro (C3).

**Veredito (decisão 12): fase NÃO dominada** — gulosa vence com 3★; sorteada tira 3★ em 39% de 100 partidas (mínimo 80%).

| Agente | Partidas | Vitórias | 3★ | Sem perder vidas | Estrelas (média) | Vidas | Onda | Retorno | Minutos (dp) | Ouro sobrando | Chamadas no meio da onda |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rede gulosa | 1 | 100% | 100% | 100% | 3.00 | 20.0 | 14.0 | +2.50 | 7.0 ± 0.0 | 111 | 12.0 |
| rede sorteada | 100 | 78% | 39% | 28% | 1.80 | 11.9 | 14.0 | +1.26 | 6.9 ± 0.4 | 80 | 11.6 |
| rede gulosa, perturbada | 10 | 40% | 10% | 0% | 0.90 | 4.9 | 13.2 | -0.01 | 6.1 ± 1.6 | 96 | 10.9 |
| heurístico | 1 | 100% | 0% | 0% | 2.00 | 12.0 | 14.0 | +1.60 | 11.2 ± 0.0 | 197 | 0.0 |
| **melhor humano** | 1 | 100% | 100% | 100% | 3 | 20 | todas | — | 11.6 | 134 | — |

## Comparação com o melhor humano

| | Vidas | Ouro sobrando | Minutos |
|---|---|---|---|
| rede gulosa | 20 | 111 | 7.0 |
| melhor humano | 20 | 134 | 11.6 |

## Etapa C: comparação com a referência

Referência: `resultados\treinos\c3_f5b\melhor_rede.pt`

| | Vitórias | 3★ | Vidas | Sem perder vidas | Minutos | Ouro sobrando | Chamadas no meio da onda |
|---|---|---|---|---|---|---|---|
| gulosa, referência | 100% | 100% | 20.0 | 100% | 10.21 | 159 | 0.0 |
| gulosa, nova | 100% | 100% | 20.0 | 100% | 6.96 | 111 | 12.0 |
| sorteada, referência | 100% | 92% | 19.3 | 89% | 10.30 | 142 | 0.0 |
| sorteada, nova | 78% | 39% | 11.9 | 28% | 6.86 | 80 | 11.6 |

Variação do tempo: gulosa -31.9%, sorteada -33.4%.

**Portão: FALHA** — gulosa ok (vence com 3★ e vidas >= referência); sorteada não ok (3★ >= 87%, vitórias >= referência − 1 pp).
**Meta C1: não cumprida** — gulosa em 68.1% do tempo da referência (meta: <= 90% e portão).

Partida gulosa exportada: `partida_gulosa.json`.
