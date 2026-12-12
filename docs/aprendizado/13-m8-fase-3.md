# M8: Fase 3 (level_03)

## Resultado

**Fase 3 dominada** pelo critério da decisão 12 (`resultados/m8/level_03_rede.md`):

| Agente | Partidas | Vitórias | 3★ | Vidas (média) |
|---|---|---|---|---|
| rede gulosa | 1 | 100% | 100% | 20 |
| rede sorteada | 100 | 98% | **96%** (mínimo 80%) | 19,2 |
| rede gulosa, perturbada | 10 | 100% | 30% | 14,8 |
| heurístico | 1 | 100% | 0% | 12 |
| melhor humano | 1 | 100% | 100% | 20 |

A gulosa empata com o melhor humano em vidas (20), sobra mais ouro (162 × 81) e é um pouco mais rápida (6,3 × 6,7 min). Repetida no próprio Monstervale (`capturar_partidas.gd`): vitória, 20 vidas, 25 ações, nenhum clique falho. Vídeos em `resultados/m8/`: `rede_level_03.mp4` e `rede_level_03_4x.mp4`.

## Como

A mesma receita que resolveu a Fase 2 (docs/aprendizado/12-m8-fase-2.md), sem nenhum ajuste:

1. `ferramentas/imitar.py --fase level_03 --partir-de resultados/m6/level_01_rede_1M.pt --coef-valor 0.5`. Das cinco partidas humanas que terminaram, só a `20-23-07` continua 3★ no ambiente por fase de construção (20 vidas, 13 ações, nenhuma inválida); a `21-21-02` cai de 2★ para 1★ e as três derrotas continuam derrotas. O imitar.py relatou 100% de acerto nos 25 passos da demonstração em 182 épocas, mas a medida real depois do treino era 96% (um bug na medição, achado na Fase 4: a acurácia era medida antes de cada passo do otimizador). Mesmo assim, a gulosa da rede imitada já vence com 3★ (18 vidas), usando cinco classes: arqueiro, guerreiro, mago, lanceiro e druida.
2. `treinar_fase.py --fase level_03 --partir-de rede_imitada.pt --imitacao-coef 0.5 --imitacao-ate 0.5`. O PPO parou sozinho em 92 mil passos (~22 min), com 96% de 3★ na janela de treino.

A Fase 3 é a primeira com lanceiro e druida, e a rede nunca tinha visto essas classes. A rede convolucional não precisou de mudança: o canal da classe já tinha espaço para as 7 classes desde o M3 (decisão 6), e a imitação ensinou onde usá-las.

## O que fica

- A transferência + imitação foi direta: nenhum treino exploratório, ao contrário da Fase 2.
- A robustez melhorou em relação à Fase 2 (3★ em 30% das partidas perturbadas, contra 10%), mas segue baixa: a rede aprendeu esta fase, não a ideia geral. É assunto da etapa D.
