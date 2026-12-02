# Avaliação de melhor_rede.pt em level_05

Modo da rede: decidir por ouro (C3).

**Veredito (decisão 12): FASE DOMINADA** — gulosa vence com 3★; sorteada tira 3★ em 92% de 100 partidas (mínimo 80%).

| Agente | Partidas | Vitórias | 3★ | Sem perder vidas | Estrelas (média) | Vidas | Onda | Retorno | Minutos (dp) | Ouro sobrando | Chamadas no meio da onda |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rede gulosa | 1 | 100% | 100% | 100% | 3.00 | 20.0 | 14.0 | +2.50 | 10.2 ± 0.0 | 159 | 0.0 |
| rede sorteada | 100 | 100% | 92% | 89% | 2.91 | 19.3 | 14.0 | +2.42 | 10.3 ± 0.2 | 142 | 0.0 |
| rede gulosa, perturbada | 10 | 60% | 40% | 30% | 1.50 | 8.9 | 14.0 | +0.77 | 10.5 ± 0.2 | 163 | 0.0 |
| heurístico | 1 | 100% | 0% | 0% | 2.00 | 12.0 | 14.0 | +1.60 | 11.2 ± 0.0 | 197 | 0.0 |
| **melhor humano** | 1 | 100% | 100% | 100% | 3 | 20 | todas | — | 11.6 | 134 | — |

## Comparação com o melhor humano

| | Vidas | Ouro sobrando | Minutos |
|---|---|---|---|
| rede gulosa | 20 | 159 | 10.2 |
| melhor humano | 20 | 134 | 11.6 |

## Etapa C: comparação com a referência

Referência: `resultados\treinos\f5_imitacao_ppo\rede_261120.pt`

| | Vitórias | 3★ | Vidas | Sem perder vidas | Minutos | Ouro sobrando | Chamadas no meio da onda |
|---|---|---|---|---|---|---|---|
| gulosa, referência | 100% | 100% | 19.0 | — | 10.68 | 312 | — |
| gulosa, nova | 100% | 100% | 20.0 | 100% | 10.21 | 159 | 0.0 |
| sorteada, referência | 100% | 89% | 18.3 | — | 10.60 | 313 | — |
| sorteada, nova | 100% | 92% | 19.3 | 89% | 10.30 | 142 | 0.0 |

Variação do tempo: gulosa -4.4%, sorteada -2.8%.

**Portão: PASSA** — gulosa ok (vence com 3★ e vidas >= referência); sorteada ok (3★ >= 84%, vitórias >= referência − 1 pp).
**Meta C1: não cumprida** — gulosa em 95.6% do tempo da referência (meta: <= 90% e portão).

Partida gulosa exportada: `partida_gulosa.json`.
