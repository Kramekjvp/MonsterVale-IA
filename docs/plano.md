# Rede neural para o Monstervale: plano e decisões

Projeto pessoal de Kramek, para aprender redes neurais e aprendizado por reforço e para se divertir. Decisões tomadas numa sessão Grill Me em 2026-11-14.

Jogo alvo: [Monstervale](https://github.com/Brenaki/Monstervale), um tower defense em Godot 4.7/GDScript com 5 fases, 7 classes de humanos com 3 níveis, 3 tipos de dano, bloqueio corpo a corpo, duas entradas a partir da Fase 3 e o chefe Rei Slime.

## Decisões

| # | Tema | Decisão | Por quê |
|---|---|---|---|
| 1 | Jogo | Monstervale, sem mudar as regras | A simulação já é separada da parte visual (`src/core/simulation.gd`) e é determinística |
| 2 | Objetivo | Etapa A: 3 estrelas em cada fase → Etapa C: otimizar cada parcela (tempo, ouro…) → Etapa D: generalizar para mapas nunca vistos | Cada etapa ensina algo novo; D exige um gerador de fases |
| 3 | Ponte com o jogo | Portar o núcleo da simulação para Python, lendo os mesmos JSONs de `data/`, com **testes de paridade** contra as partidas gravadas em `tests/fixtures/partidas` | Treino muito mais rápido que com o Godot pelo socket; a paridade garante fidelidade |
| 4 | Momento da decisão | Começa **por fase de construção** (o jogo pausa entre ondas e a rede faz várias ações, terminando em "chamar onda"); depois passa a **por eventos** **Etapa C2 (revisto em 2026-11-30):** opção `decidir_no_surgimento`. A rede decide também quando a onda termina de surgir, com monstros ainda em campo: construir/melhorar, chamar a próxima onda já (ondas sobrepostas) ou esperar o campo limpar. Desligada, o ambiente é o de antes | Partidas curtas para aprender; algumas fases pedem reação no meio da onda. Na Fase 2, 3★ é possível decidindo só entre ondas (uma partida humana 3★ repete no ambiente com 18 vidas; registrado em 2026-11-29) |
| 5 | Ações | Lista plana com **máscara**, gerada por uma **cabeça convolucional** (um mapa de notas por tipo de ação) + uma saída para "chamar onda". Prioridade de alvo fixa em "primeiro" até a etapa C Com `decidir_no_surgimento`, entra a ação "esperar" (índice 1981), válida só no fim do surgimento | Mesmo código de treino de uma lista plana, mas aprende padrões espaciais que transferem para outros mapas (D) |
| 6 | Estado | Só informação bruta. Grid 20×11: construível, caminho, progresso na rota (0 na entrada → 1 na vila), rota da próxima onda, classe do humano (one-hot ×7) e nível. Vetor global: ouro, vidas, onda atual/total, composição da próxima onda, classes liberadas e custos. Canais de monstros entram no modo por eventos Com `decidir_no_surgimento`, o vetor global ganha monstros vivos, progresso do monstro mais avançado e "meio de onda" (revisto em 2026-11-30) | A rede descobre sozinha as boas posições; canais pré-calculados (cobertura) ficam como experimento |
| 7 | Recompensa | Por onda: −(vidas perdidas ÷ vidas iniciais). No fim: bônus de vitória + bônus por estrela; derrota −(ondas que faltavam ÷ total de ondas) (**derrota graduada**, revisto em 2026-11-19; antes era −1 fixo). Nada por abates nem por ouro. **Etapa C (revisto em 2026-11-30):** a cada chamada de onda, −0,1 × (tempo de jogo da onda ÷ tempo total da partida gulosa da rede M8 da fase), e +0,25 na vitória sem perder vidas. Ouro não entra na recompensa: só desempata na leitura dos relatórios (coluna "Ouro sobrando"). Um portão escolhe a melhor rede, a mais rápida entre as que mantêm a gulosa em 3★ com vidas ≥ as da M8 e a sorteada em 3★ ≥ max(80%, M8 − 5 pp), sem perder mais de 1 pp de vitórias | Alinhada com as estrelas (3★ = ≥ 90% das vidas), sem atalhos. Com −1 fixo, toda derrota valia −2 e, na Fase 2, onde o começo do treino só perde, a rede não via diferença entre morrer cedo ou tarde. Na etapa C, o ganho máximo por tempo (0,1) vale menos que uma vida perdida numa partida perfeita (0,05 + 0,25), e o portão impede de trocar 3★/vidas por velocidade |
| 8 | Algoritmo | **PPO com máscara de ações**. Partidas humanas como régua de comparação. Quando o PPO estagna, **imitação (BC) de uma partida humana 3★** que se repete no ambiente, seguida de PPO com perda auxiliar de imitação que decai a zero (revisto em 2026-11-29). Busca (MCTS) fica como experimento futuro | Base estável e didática. Na Fase 2, seis treinos só de PPO (bloqueio de classe, bônus de novidade, currículo, entropia) estagnaram só com guerreiros; imitação + 61 mil passos de PPO dominaram a fase (docs/aprendizado/12-m8-fase-2.md) |
| 9 | Implementação | PPO próprio em PyTorch, estilo CleanRL (um arquivo), validado antes num **mini-TD de brinquedo** 5×5 | Entender o algoritmo por dentro; o brinquedo isola bugs do PPO |
| 10 | Hardware | Notebook com Arch para programar; desktop W11 (i5-10400F, 32 GB, GTX 1650) para treinar, **no Windows nativo** (revisto em 2026-11-14: o WSL2 do desktop não inicia); nuvem só se a etapa D pedir | O gargalo é a simulação na CPU: ~8–10 ambientes em paralelo |
| 11 | Repositório | Repositório próprio (`monstervale-ia`) com o Monstervale como **submódulo git fixado num commit** (`jogo/`) | Versão do jogo congelada; atualizar vira um passo consciente, seguido dos testes de paridade |
| 12 | Critério "fase dominada" | A política gulosa vence com 3★ **e** a política com sorteio tira 3★ em ≥ 80% de 100 partidas. Em todo relatório: robustez numa variante perturbada (tempos ±10%, ±1 monstro por grupo, só para medir) e comparação com a melhor partida humana (vidas, ouro sobrando, tempo) | Num jogo determinístico, uma vitória gulosa pode ser só uma sequência decorada |
| 13 | Agentes do M8 | **Um agente por fase**, cada um começando dos pesos da rede da Fase 1 (decidido em 2026-11-16). Na Fase 2, comparar com um treino do zero para medir se a transferência ajuda | A rede convolucional serve em qualquer mapa e já sabe o básico; um agente para todas as fases fica para a etapa D |

## Fatos técnicos levantados no código

- O jogo avança a simulação em passo fixo `STEP = 1/60` (`src/game/game.gd`), o que é ótimo para a paridade.
- O mapa (células construíveis e a rota) **não** está nos JSONs: vem das cenas `src/game/levels/level_0X.tscn` (TileMapLayer `Ground`/`Decor` e Path2D), lidas por `src/game/level_reader.gd`. Exportado para `dados/mapas/` no M1.
- Grid de 20×11 células de 32 px (resolução interna de 640×360). As linhas 0 e 10 nunca são construíveis (ficam sob o HUD).
- A rota nunca passa por célula construível: os humanos ficam ao lado da estrada.
- API da simulação: `place_unit`, `upgrade_unit`, `dismiss_unit`, `call_next_wave`, `can_call_next_wave`, `early_call_bonus`, `next_wave_preview`, `next_wave_routes`, `stars`, `tick(delta)`, `drain_events`.
- Sem sorte: as raízes, o atordoamento e o crítico seguem intervalos fixos.
- As partidas gravadas têm ações com `time`, `wave`, `cell`, `unit` e `level`, e um resumo por onda (vidas, ouro, abates, dano por classe).
- `tests/e2e/recorded_player.gd` repete partidas em JSON clicando na interface real. Se o agente exportar partidas nesse formato, dá para assisti-lo jogando no próprio Monstervale.
- **Risco de paridade:** no Godot, `Vector2` usa float32. Posições e distâncias no port Python devem usar float32 (NumPy) para não divergir em empates de alcance e de alvo.
- O Monstervale **não tem licença**. Estudar localmente tudo bem; para publicar o port ou os dados, pedir autorização ao autor (Brenaki).

## Roteiro da etapa A

| Marco | Entrega | Pronto quando |
|---|---|---|
| M0 | Repositório `monstervale-ia`, submódulo, ambiente Python (uv, pytest), WSL2 no desktop | `pytest` roda nas duas máquinas |
| M1 | Script Godot sem tela que exporta cada fase para `dados/mapas/level_0X.json` | 5 JSONs gerados e conferidos visualmente |
| M2 | Port de `route`, `monster`, `unit`, `game_data` e `simulation` para Python | Testes de paridade: as partidas gravadas batem onda por onda (vidas, ouro, abates) com os resumos dos JSONs |
| M3 | Ambiente Gymnasium no modo por fase de construção: estado, máscara, recompensa e exportação de partidas no formato do jogo | Uma partida aleatória com máscara roda do começo ao fim; a partida exportada é aceita pelo `recorded_player` |
| M4 | Linhas de base: aleatório com máscara e robôs heurísticos (estilo dos testes de balanceamento) | Tabela de resultados por fase |
| M5 | PPO próprio + mini-TD 5×5 | O PPO resolve o brinquedo de forma consistente (várias sementes) |
| M6 | Treino na Fase 1 | Critério da decisão 12 cumprido; relatório com a comparação humana |
| M7 | Assistir ao agente no Godot | Vídeo/GIF do agente vencendo a Fase 1 |
| M8 | Fases 2 a 5, um agente por fase partindo da rede da Fase 1 (decisão 13) | Critério cumprido em cada fase |

## Para decidir depois

- Modo por eventos: quais eventos disparam decisões; canais de monstros no estado.
- Etapa C, parte C1 (aprovada em 2026-11-30): recompensa de tempo no modo por construção (a rede aprende a matar mais cedo). Sucesso: gulosa ≤ 90% do tempo da M8 passando no portão; meta de 20 vidas nas 5 fases.
- Etapa C, parte C2 (aprovada em 2026-11-30): decidir também no fim do surgimento (chamar a próxima onda com monstros em campo, como o humano da Fase 1 em 2,8 min). Os pesos das redes atuais são expandidos (entradas novas com peso zero, "esperar" começando muito provável), para começar jogando igual. Mesma recompensa e mesmo portão da C1.
- Resultado da C2 na F1 (2026-12-01): só −1,6% de tempo. Chamar cedo perde vidas com a defesa da rede; o ganho está em construir melhor. A partida humana de 2,8 min é de uma versão antiga do jogo (arqueiro a 50) e não se reproduz; a de 5,2 min (preços atuais, sem sobrepor ondas) repete em 4,0 min. Próximo experimento: imitação dessa partida no modo C2 com a recompensa de tempo.
- Etapa C3, decisão por ouro (aprovada em 2026-12-01, revisa a decisão 4): pontos de decisão extras no meio da onda sempre que o ouro alcança o custo de alguma ação útil (colocar ou melhorar), com limite de pontos por onda. Motivo: nas partidas humanas vencedoras, 107 melhorias foram feitas no meio da onda contra 28 entre ondas; a rede só constrói com o campo limpo. Começa depois do experimento de imitação da C2.
- Etapa D, busca direta no simulador (aprovada em 2026-12-01): o simulador é determinístico, igual ao jogo, e joga uma partida em ~1 s. Um otimizador muda o plano da partida (instante e lugar de cada construção, melhorias, quando chamar cada onda) e mede o resultado exato. O critério é lexicográfico: vencer, 3★, vidas máximas, menor tempo e, no desempate, mais ouro. As sementes são a gulosa da rede e as partidas humanas. O melhor plano vira demonstração: clonar e depois PPO, a receita da F1. Piso teórico por fase (soma dos surgimentos): F1 110 s, F2 139 s, F3 102 s, F4 107 s, F5 130 s.
- Decisão do Kramek (2026-12-01): sem novas partidas humanas. A rede aprende sozinha (PPO com C3) e a etapa D busca combinações a partir das partidas da própria rede. A F1, que partiu de uma demonstração humana, será refeita só com PPO C3 para comparar.
- **A testar (pedido do Kramek, 2026-12-01): prioridade de ataque.** O jogo tem 4 prioridades por unidade ("first", "last", "strongest", "closest"; `unit.gd` e `_target_score` em `simulation.gd`), trocadas em ciclo. Hoje a rede usa sempre "first" (decisão 5). Plano do teste:
  1. Na busca da etapa D, entra a mutação "trocar a prioridade de uma unidade", com o ciclo registrado no plano e repetido no Godot. Medir quanto tempo isso ganha por fase.
  2. Se ganhar, entra para a rede como um tipo de ação por célula, "ciclar prioridade" (tipo 9), com a prioridade atual de cada unidade num canal novo do grid. Isso muda a decisão 5 e o formato da rede: expandir os pesos como na C2.
  - **Resultado do passo 1 (2026-12-02):** a busca com prioridade ganhou de 0 a 2% por fase, dentro da variação entre buscas (na F4 o controle sem prioridade foi melhor). O passo 2 fica em espera e a decisão 5 não muda. Detalhes em docs/aprendizado/16.
- **Critério de aceite (decisão do Kramek, 2026-12-03):** uma rede nova vale pela partida gulosa conferida no Godot (3★, 20 vidas, mais rápida). O portão da sorteada (3★ e vitórias) deixa de ser obrigatório e passa a ser só métrica de robustez.
- Depois da etapa D: canais de monstros no estado e MCTS com a rede (iteração de especialista).
- Etapa D: gerador de fases (caminhos, entradas, áreas construíveis, ondas) e o protocolo de teste com as 5 fases reais como conjunto nunca visto.
- Experimentos: canais de cobertura × estado bruto; CPU × GPU.
