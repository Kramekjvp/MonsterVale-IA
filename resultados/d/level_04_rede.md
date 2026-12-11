# Avaliação de f04_clone100.pt em level_04

Modo da rede: decidir por ouro (C3).

**Veredito (decisão 12): fase NÃO dominada** — gulosa vence com 3★; sorteada tira 3★ em 43% de 100 partidas (mínimo 80%).

| Agente | Partidas | Vitórias | 3★ | Sem perder vidas | Estrelas (média) | Vidas | Onda | Retorno | Minutos (dp) | Ouro sobrando | Chamadas no meio da onda |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rede gulosa | 1 | 100% | 100% | 100% | 3.00 | 20.0 | 13.0 | +2.50 | 4.8 ± 0.0 | 186 | 12.0 |
| rede sorteada | 100 | 84% | 43% | 36% | 2.00 | 13.7 | 13.0 | +1.51 | 4.8 ± 0.2 | 206 | 12.0 |
| rede gulosa, perturbada | 10 | 40% | 40% | 30% | 1.20 | 7.8 | 12.1 | +0.27 | 4.2 ± 1.0 | 205 | 11.1 |
| heurístico | 1 | 0% | 0% | 0% | 0.00 | 0.0 | 13.0 | -1.08 | 11.1 ± 0.0 | 107 | 0.0 |
| **melhor humano** | 1 | 100% | 100% | 100% | 3 | 20 | todas | — | 10.4 | 78 | — |

## Comparação com o melhor humano

| | Vidas | Ouro sobrando | Minutos |
|---|---|---|---|
| rede gulosa | 20 | 186 | 4.8 |
| melhor humano | 20 | 78 | 10.4 |

## Etapa C: comparação com a referência

Referência: `resultados\treinos\d_ppo\f4_imit\rede.pt`

| | Vitórias | 3★ | Vidas | Sem perder vidas | Minutos | Ouro sobrando | Chamadas no meio da onda |
|---|---|---|---|---|---|---|---|
| gulosa, referência | 100% | 100% | 20.0 | 100% | 4.84 | 186 | 12.0 |
| gulosa, nova | 100% | 100% | 20.0 | 100% | 4.80 | 186 | 12.0 |
| sorteada, referência | 100% | 72% | 18.4 | 70% | 4.86 | 189 | 12.0 |
| sorteada, nova | 84% | 43% | 13.7 | 36% | 4.81 | 206 | 12.0 |

Variação do tempo: gulosa -0.9%, sorteada -1.0%.

**Portão: FALHA** — gulosa ok (vence com 3★ e vidas >= referência); sorteada não ok (3★ >= 80%, vitórias >= referência − 1 pp).
**Meta C1: não cumprida** — gulosa em 99.1% do tempo da referência (meta: <= 90% e portão).

Partida gulosa exportada: `partida_gulosa.json`.
