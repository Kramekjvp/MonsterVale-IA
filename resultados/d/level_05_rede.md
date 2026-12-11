# Avaliação de f05_clone100.pt em level_05

Modo da rede: decidir por ouro (C3).

**Veredito (decisão 12): fase NÃO dominada** — gulosa vence com 3★; sorteada tira 3★ em 34% de 100 partidas (mínimo 80%).

| Agente | Partidas | Vitórias | 3★ | Sem perder vidas | Estrelas (média) | Vidas | Onda | Retorno | Minutos (dp) | Ouro sobrando | Chamadas no meio da onda |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rede gulosa | 1 | 100% | 100% | 100% | 3.00 | 20.0 | 14.0 | +2.50 | 6.7 ± 0.0 | 118 | 12.0 |
| rede sorteada | 100 | 58% | 34% | 27% | 1.39 | 9.2 | 13.7 | +0.68 | 6.0 ± 1.1 | 125 | 11.7 |
| rede gulosa, perturbada | 10 | 0% | 0% | 0% | 0.00 | 0.0 | 11.5 | -1.25 | 4.3 ± 1.8 | 149 | 9.8 |
| heurístico | 1 | 100% | 0% | 0% | 2.00 | 12.0 | 14.0 | +1.60 | 11.2 ± 0.0 | 197 | 0.0 |
| **melhor humano** | 1 | 100% | 100% | 100% | 3 | 20 | todas | — | 11.6 | 134 | — |

## Comparação com o melhor humano

| | Vidas | Ouro sobrando | Minutos |
|---|---|---|---|
| rede gulosa | 20 | 118 | 6.7 |
| melhor humano | 20 | 134 | 11.6 |

## Etapa C: comparação com a referência

Referência: `D:\monstervale_tmp\treinos\f5_imit\rede.pt`

| | Vitórias | 3★ | Vidas | Sem perder vidas | Minutos | Ouro sobrando | Chamadas no meio da onda |
|---|---|---|---|---|---|---|---|
| gulosa, referência | 100% | 100% | 20.0 | 100% | 6.96 | 111 | 12.0 |
| gulosa, nova | 100% | 100% | 20.0 | 100% | 6.74 | 118 | 12.0 |
| sorteada, referência | 78% | 39% | 11.9 | 28% | 6.86 | 80 | 11.6 |
| sorteada, nova | 58% | 34% | 9.2 | 27% | 5.99 | 125 | 11.7 |

Variação do tempo: gulosa -3.1%, sorteada -12.7%.

**Portão: FALHA** — gulosa ok (vence com 3★ e vidas >= referência); sorteada não ok (3★ >= 80%, vitórias >= referência − 1 pp).
**Meta C1: não cumprida** — gulosa em 96.9% do tempo da referência (meta: <= 90% e portão).

Partida gulosa exportada: `partida_gulosa.json`.
