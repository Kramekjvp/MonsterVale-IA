# M8: Fases 4 e 5 (level_04, level_05)

## Resultado

As duas fases estão **dominadas** pelo critério da decisão 12, com a mesma receita das Fases 2 e 3: a rede da Fase 1 imita uma partida humana 3★ e depois o PPO refina, com uma perda auxiliar de imitação que vai a zero.

| Fase | Gulosa | Sorteada (100 partidas) | Perturbada (10) | Melhor humano | PPO |
|---|---|---|---|---|---|
| 4 (13 ondas) | 3★, 20 vidas, 10,2 min | 100% vitórias, **95% 3★** | 80% vitórias, 10% 3★ | 3★, 20 vidas, 10,4 min | 153 mil passos |
| 5 (14 ondas, Rei Slime) | 3★, 19 vidas, 10,7 min | 100% vitórias, **89% 3★** | 70% vitórias, 0% 3★ | 3★, 20 vidas, 11,6 min | 261 mil passos |

As partidas gulosas, repetidas no próprio Monstervale (`capturar_partidas.gd`), vencem sem clique falho: Fase 4 com 20 vidas, Fase 5 com 19. Relatórios em `resultados/m8/level_0{4,5}_rede.md`; vídeos em `resultados/m8/rede_level_0{4,5}*.mp4`.

Em ambas, a rede termina mais rápido que o melhor humano e com mais ouro sobrando. Na Fase 5 ela perde uma vida a mais que ele.

## Fase 4

- A partida humana `09-55-49` (2★ para o humano) repete no ambiente por fase de construção com **3★ e 20 vidas**: adiar as ações do meio da onda para a construção seguinte acabou ajudando.
- **Bug achado aqui:** o `imitar.py` relatava 100% de acerto, mas a gulosa da rede imitada saía da demonstração no passo 6 e tirava 2★. A acurácia era medida *durante* a época, com os pesos de antes de cada passo do otimizador; a medida real depois do treino era 96% (também na Fase 3). Corrigido em 3b1c0b9: a acurácia e a parada antecipada agora usam os pesos do fim da época.
- No PPO, o 3★ da janela de treino caiu de 68% para 51% antes de subir até 98%: o PPO afasta a política da demonstração no começo, e a perda de imitação a puxa de volta.

## Fase 5

- A única partida humana (`12-12-05`, 3★) cai para **1★ e 5 vidas** quando repetida só entre ondas: na Fase 5 o humano agiu no meio das ondas em momentos que importam.
- `ferramentas/ajustar_partida.py` procura (busca em feixe) quais ações do meio de onda **antecipar** para a construção anterior. Antecipar 4 ações (o druida da onda 5 e três melhorias das ondas 9 e 10) dá **3★ com 19 vidas**. A partida ajustada está em `dados/partidas_ajustadas/` e a imitação a lê com `--pasta-partidas`.
- A gulosa da rede treinada, com as ações antecipadas, vence também no jogo real (19 vidas, nenhum clique falho).
- O PPO estabilizou em ~91% de 3★ na janela de treino e não chegou aos 95% da parada automática. A avaliação oficial do checkpoint de 261 mil passos já cumpria a decisão 12 (89% ≥ 80%), então parei o treino ali.

## O que fica

- **Robustez baixa.** Nas variantes perturbadas (tempos ±10%, ±1 monstro), a rede da Fase 5 ainda vence 70%, mas nunca com 3★. A rede aprendeu cada fase, não a ideia geral. É o assunto da etapa D.
- **Decidir só entre ondas** bastou para 3★ em todas as cinco fases, mas na Fase 5 só depois de antecipar ações humanas. O modo por eventos (decisão 4) continua sendo a forma natural de agir no meio da onda.
- **Disco.** O AVI do Movie Maker passa de 1 GB numa partida de 10 minutos; com o C: cheio, o vídeo da Fase 4 falhou na primeira vez. Os AVIs agora vão para o D: e são apagados depois da conversão.
