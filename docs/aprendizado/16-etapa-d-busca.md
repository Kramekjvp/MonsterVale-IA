# Etapa D: busca direta no simulador

**Resultado na Fase 1:** em 20 min com 4 processos, a busca partiu da gulosa da rede (3,74 min, 20 vidas, 3★) e chegou a **2,385 min, 20 vidas, 3★** (−36%). O Godot repetiu o plano: `won`, 20 vidas, ouro 92, 8586 quadros, exatamente como o ambiente, sem clique falho. A busca fez ~150 avaliações por minuto (2995 em 20 min). O piso teórico da F1 (soma dos surgimentos) é 110 s = 1,83 min.

## O que é

Em vez de treinar uma rede para descobrir uma boa partida, **procuramos a partida diretamente**. Um *plano* é o próprio JSON das partidas humanas e dos relatórios: `actions` (onda, instante, ação, classe, célula) e `waves` (`started_at`, `cleared_at`). Um otimizador muda o plano, repete a partida no simulador e mede o resultado. O melhor plano vira uma demonstração para clonar na rede e passar por PPO (a receita que levou a F1 de 7,36 para 3,74 min).

## Por que funciona num simulador determinístico

- A mesma entrada dá **exatamente** a mesma partida. A nota de um plano não tem ruído: uma melhora medida uma vez é uma melhora de verdade, e a busca pode ser gulosa, sem médias de várias partidas.
- Não há recompensa moldada. O critério é lexicográfico: venceu, estrelas, vidas, −tempo, ouro final (e, só no último desempate, o plano com menos ações). Quem perde é comparado por ondas iniciadas e vidas.
- Cada avaliação custa cerca de 1 s (dominado pela simulação), o que é barato perto de um treino de PPO. As avaliações são independentes e rodam em paralelo.

A desvantagem: o plano vale para UMA fase e UMA partida (sem sorteios). Ele não generaliza sozinho; é a clonagem e o PPO que passam o conhecimento para a rede.

## Repetição do plano (`monstervale_ia/busca.py`, `repetir_plano`)

É a `imitacao.demonstracao_humana_c3` com pontos de decisão densos (`ganho_ouro_parada=1`, `max_pontos_ouro=200`, `intervalo_min_ouro=15`, em `PARAMETROS_PADRAO`; ficam em `config.json` e **a rede tem que jogar com os mesmos valores**) e duas generalizações:

- cada ação é aplicada no 1º ponto de decisão em que o instante relativo à chamada da onda dela já passou e a máscara permite; senão fica pendente. Com o campo limpo o tempo não passa até a próxima chamada, então todas as ações da onda corrente já valem;
- a chamada da onda n+1 com a onda n em campo só acontece no 1º ponto de decisão depois do atraso planejado; sem atraso ("campo limpo"), espera a onda acabar e chama na hora.

Ação inválida vira pendente e não quebra nada. A repetição é determinística (testado, inclusive demonstração e observações). `_permitida` evita montar a máscara inteira a cada decisão e é testada contra `action_masks()`.

## Mutações (`monstervale_ia/plano.py`, todas puras)

O plano é decomposto em `acoes` (onda, instante relativo, ação, classe, célula) e `atrasos` (instante da chamada de cada onda, ou `None` = campo limpo). Mutações: mover o instante de uma ação (±Δ, para a onda vizinha ou o fim da anterior), trocar a célula de um colocar (vizinha ou qualquer; leva junto as melhorias e o dispensar do mesmo ocupante), trocar a classe, inserir colocar/melhorar/dispensar, remover (um colocar leva a cadeia dele), mudar o instante da chamada de uma onda (mais cedo, mais tarde, "no campo limpo") e trocar a ordem de duas ações.

Invariantes (`_normalizar`): colocar só em célula construível e livre naquele ponto da sequência, de classe liberada na fase; melhorar só em célula ocupada com nível < 3; dispensar só em célula ocupada. Se a mutação sorteada não cabe, tenta outra; no fim devolve o plano igual. O ouro não entra: o plano que precisa de mais ouro do que há só deixa ações pendentes.

## Busca (`buscar`, `ferramentas/otimizar_plano.py`)

**Busca local (1+λ) com reinícios.** A cada rodada: λ vizinhos do plano atual (1 a 4 mutações empilhadas), avaliados em paralelo (`multiprocessing`, spawn); o melhor vira o atual se não for pior (movimento lateral permitido, para andar em platôs). Sem melhora por `paciencia` rodadas, reinicia de um ótimo local guardado ou de uma semente, com perturbação de 4 a 8 mutações. Por que não recozimento ou feixe: a avaliação é exata e barata em lote, então um lote de vizinhos por rodada aproveita bem os processos, e os reinícios cobrem o que o recozimento daria (fugir de ótimos locais) com um código bem menor. Com semente fixa e número de avaliações fixo, o resultado se repete (testado).

A cada melhora, o plano é regravado a partir da repetição (os tempos viram os reais; repetir esse plano dá a mesma nota, testado) e saem os arquivos: `melhor_plano.json` (formato do Godot, com os ajustes de `salvar_relatorio`), `melhor_plano_busca.json` (tempos reais, serve de semente para outra busca), `melhor_demo.pt`, `historico.csv`, `config.json`, `resumo.json`.

```bash
uv run python ferramentas/otimizar_plano.py level_01 --sementes resultados/c2/level_01_partida_gulosa.json --minutos 20 --processos 4 --saida D:/monstervale_tmp/d_f1 --semente 0
# o Godot repete o plano (os caminhos são relativos a jogo/):
godot --headless --path jogo -s ../ferramentas/capturar_partidas.gd -- ../saida.json ../pasta_com_o_plano
# clonar: ferramentas/clonar_demo.py ORIGEM.pt --demos melhor_demo.pt --fase level_01 --saida NOVA.pt --decidir-por-ouro
```

## Resultado na F1 (semente 0, 4 processos, 20 min)

| Tempo da busca | Partida (min) |
|---|---|
| 0 (gulosa da rede) | 3,743 |
| 1 min | 3,26 |
| 3 min | 2,64 |
| 7 min | 2,42 |
| 11 min | 2,385 |
| 20 min | 2,385 |

O plano achado usa só arqueiros numa fileira (células (6,5), (5,5), (4,5), (1,5)), melhora todos até o nível 3 e **sobrepõe quase todas as ondas** (chama a onda n+1 de 6 a 18 s depois da n). A gulosa da rede nunca chamava cedo (Etapa C: chamar cedo ao acaso perdia vidas). A busca descobriu em que momentos a defesa aguenta. A partida cai 36% mas ainda fica a 0,55 min do piso teórico; vale rodar mais tempo, com outras sementes (`--semente`) e com as partidas humanas.

Os arquivos pequenos estão em `resultados/d/level_01/`; a demonstração (`melhor_demo.pt`, 2 MB) ficou no D:.

## Testes

`testes/test_plano_busca.py` (formato, mutações válidas e sem efeito colateral) e `testes/test_busca.py` (repetição determinística, pendentes, busca minúscula nunca piora, plano exportado repete, demonstração dentro da máscara). Lentos: busca em paralelo igual à serial e `test_busca_godot.py` (o Godot repete o melhor plano de uma busca curta na F1).

## Busca → clonar → PPO na F1 (2026-12-02)

A rede clonada do plano de 2,385 min (`resultados/d/level_01_clonada.pt`) jogava o plano na gulosa, mas a sorteada só fazia 40% de 3★: uma ação um pouco diferente e a defesa sem folga cedia. O PPO partindo dela (300 mil passos, entropia 0,01, recompensa de tempo 0,1 e bônus de partida perfeita 0,25, portão de 95% de 3★ e 20 vidas) herdou o modo denso de pontos (1/200/15) da config da rede e corrigiu a fragilidade sem perder o tempo:

| | Gulosa | Sorteada (100 partidas) |
|---|---|---|
| Rede C2 (clonar humano + PPO) | 3,74 min, 20 vidas | 99% 3★, 3,75 min |
| **Busca → clonar → PPO** | **2,45 min, 20 vidas** | 99% vitórias, 99% 3★, 19,8 vidas, 2,47 min |

São −34,6% de tempo. O Godot repetiu a partida gulosa: venceu em 2,447 min com 20 vidas, sem nenhum clique falho. Ela é 4 s mais lenta que o plano da busca, preço da robustez. Arquivos em `resultados/d/` (`level_01_rede.*`, `captura_f1_ppo.json`); rede e vídeo no D:.

## Prioridade de ataque na busca (passo 1 do teste pedido pelo Kramek)

Pergunta: trocar a prioridade de alvo das unidades (`first`, `last`, `strongest`, `closest`, em ciclo, `cycle_priority`) acelera a partida? A rede sempre usa `first`; a busca pode testar sem mexer na rede.

- **No plano**: nova ação `priority` (uma por clique do ciclo), com o mesmo esquema de tempo das outras (instante relativo à chamada da onda). Não gasta ouro nem tempo, então a repetição (`repetir_plano`) a aplica direto na simulação no primeiro ponto de decisão em que o instante já passou e há unidade na célula; sem unidade ela fica pendente, como as outras ações inválidas.
- **Mutação `trocar_prioridade`** (peso 8 de 103): insere um ciclo de 1 a 3 cliques numa unidade que existe naquele instante, ou remove um ciclo existente. Está ligada por padrão e se desliga com `--sem-prioridade` em `ferramentas/otimizar_plano.py` (sem ela o sorteio é idêntico ao de antes, então dá para comparar as duas buscas com a mesma semente). Planos sem prioridade dão exatamente a mesma nota de antes.
- **Repetição no Godot**: o recorded_player do jogo não conhece a ação, então um plano com prioridade não pode usar o `melhor_plano.json`. Em vez dele a busca grava `melhor_roteiro.json`, um roteiro de quadros absolutos no formato de entrada de `ferramentas/executar_roteiro.gd` (ações do ambiente mais os cliques, na ordem em que aconteceram). Isso funciona porque o ambiente age antes de avançar o quadro, igual ao roteiro. O teste lento `testes/test_busca_prioridade.py` roda esse roteiro no Godot e exige impressões digitais idênticas às do Python em todos os quadros.
- **Demonstração**: a rede não tem a ação de prioridade, então `melhor_demo.pt` não existe para um plano com prioridade (a busca avisa e apaga sobras de um melhor anterior). Clonar e PPO só se o melhor plano não usa prioridade, ou depois do passo 2 do plano (tipo de ação 9 e canal de prioridade no grid).

Por que não o `melhor_plano.json`: o relatório do ambiente não registra o clique, e o jogador gravado o ignoraria. O `melhor_plano_busca.json` (a semente de outra busca) registra os cliques, então a busca retoma de onde parou.

## Busca nas F2–F5 (2026-12-02, semente 0, 3 processos, 60 min por fase, sem prioridade)

Partindo da partida gulosa da rede de cada fase. O Godot repetiu os quatro planos: vitória com 20 vidas e nenhum clique falho (`resultados/d/captura_busca_f2_f5.json`).

| Fase | Rede (C3) | Busca | Ganho | Avaliações |
|---|---|---|---|---|
| F2 | 4,31 min | **3,49 min** | −19% | 4414 |
| F3 | 5,59 min | **2,97 min** | −47% | 3515 |
| F4 | 9,92 min | **5,17 min** | −48% | 1018 |
| F5 | 10,21 min | **6,86 min** | −33% | 1263 |

F4 e F5 têm partidas longas e tiveram só ~1000 avaliações: ainda há margem com mais tempo. Os arquivos estão em `resultados/d/level_0N/`.

## Prioridade de ataque vale a pena? (rodada 2, 2026-12-02)

Duas buscas de 60 min (semente 1, 3 processos), ambas partindo do melhor plano da rodada 1: uma com a mutação de prioridade e outra sem (`--sem-prioridade`, controle). Todos os planos foram repetidos no Godot com 20 vidas. Os que trocam prioridade foram repetidos via `executar_roteiro.gd` e deram prints idênticos ao Python quadro a quadro.

| Fase | Rodada 1 | Com prioridade | Cliques de prioridade | Sem prioridade (controle) |
|---|---|---|---|---|
| F2 | 3,49 | **3,42** | 3 | 3,49 |
| F3 | 2,97 | **2,83** | 0 | 2,96 |
| F4 | 5,17 | 5,12 | 4 | **4,80** |
| F5 | 6,86 | **6,72** | 3 | 6,74 |

**Conclusão:** o ganho da prioridade é pequeno (−2% na F2, ~0 na F5) e fica dentro da variação entre buscas. O melhor F3 "com prioridade" nem usa prioridade, e na F4 o controle foi melhor. A busca local acha prioridade útil em alguns pontos, mas o tempo vem de onde e quando construir e de quando chamar as ondas. Por isso o passo 2 (ação de prioridade na rede, mudando a decisão 5) **não se paga por enquanto**: fica registrado, e a rede continua com "first". Um teste mais forte usaria várias sementes por fase.

Melhores planos sem prioridade (clonáveis pela rede): F2 3,49 · F3 2,83 · F4 4,80 · F5 6,74 min. Arquivos em `resultados/d/level_0N/rodada2_{prioridade,controle}/`.

## Busca → clonar → PPO nas F2–F4 (2026-12-03)

- **Clonagem:** com 500 épocas, a acurácia ficou em 93–97% e as gulosas da F3 e F5 perderam. Não havia rótulos conflitantes: faltava treino. Com até 4000 épocas, a clonagem chegou a 98–100%. Na F3, o plano de 2,83 min não clonou (96%, perde). O de 2,97 min clonou a 100%.
- **PPO comum** (entropia 0,01): na F2 deu certo (4,00 min). Na F4 ficou instável e na F5 desandou de 3★ para 1★. Os planos da busca são justos, sem folga, e a exploração os quebra.
- **PPO conservador** (entropia 0,005, taxa 1e-4, imitação do plano com peso 0,5 durante todo o treino): melhorou F3 e F4. Na F2 ficou pior que o comum. Na F5 ainda não converge (74% de vitórias com sorteio).

**Decisão do Kramek (2026-12-03):** vale a partida gulosa, que é determinística, sempre igual e vira vídeo, desde que conferida no Godot com 3★ e 20 vidas. A robustez com sorteio vira só métrica.

| Fase | Rede anterior | Nova (gulosa, Godot) | Vitórias / 3★ com sorteio | Rede |
|---|---|---|---|---|
| F2 | 4,31 | **4,00** (−7%) | 95% / 94% | PPO comum (`d_ppo/f2`) |
| F3 | 5,58 | **2,97** (−47%) | 93% / 92% | PPO conservador (`d_ppo/f3_imit`) |
| F4 | 9,92 | **4,84** (−51%) | 100% / 72% | PPO conservador (`d_ppo/f4_imit`, rede final) |
| F5 | 10,21 | **6,96** (−32%) | 78% / 39% | PPO conservador (`d_ppo/f5_imit`, rede final) |

Na F2, o PPO se afastou do plano da busca (3,49 min) e ficou em 4,00 min. Os arquivos estão em `resultados/d/`, e as redes e logs completos no D: (`D:/monstervale_tmp/treinos`).

Na F5, a gulosa do PPO conservador oscilava durante o treino entre 3★/20 vidas e 2★/14 vidas. A rede final caiu num ponto de 3★/20: conferida no Godot (2026-12-04), vence com 20 vidas em 25039 quadros (6,96 min, sem cliques falhos). É a menos robusta das cinco (39% de 3★ com sorteio), mas vale pela decisão acima.

## F2: o clone sozinho basta (2026-12-04)

O clone do plano de 3,49 min tinha parado em 98,5% de acerto, e o PPO que veio dele fez 4,00 min. Continuando a clonagem a partir dele, o acerto chegou a 100% em 515 épocas. Com 100%, a gulosa repete o plano da busca: **3,49 min**, 3★ e 20 vidas, conferida no Godot (12563 quadros, sem cliques falhos). Com sorteio: 90% de vitórias e 82% de 3★. O outro plano de 3,49 (controle da rodada 2), clonado da rede C3, ficou em 98% de acerto e perde.

Lição: quando a clonagem chega a 100%, o PPO por cima só atrapalha, porque o plano da busca já é o alvo. O PPO serve para quando a clonagem não fecha.

Obs.: o C: chegou a 0 MB nesse dia, e o numpy do `.venv` ficou corrompido (access violation em `linspace`). Foi resolvido com `uv sync --reinstall-package numpy`, e os testes rápidos passaram (401).

## F3, F4 e F5: clone a 100% (2026-12-11)

A F2 foi refeita do mesmo jeito: continuar a clonagem até 100% de acerto, partindo da rede já clonada de cada fase (`resultados/d/level_0N_clonada.pt`), sem PPO por cima. A gulosa passa a repetir o plano da busca. Todas foram conferidas no Godot, com 3★, 20 vidas e nenhum clique falho:

| Fase | Antes | Agora | Plano da busca | Épocas até 100% |
|---|---|---|---|---|
| F3 | 2,97 | **2,83** | dp_f3 | 1171 |
| F4 | 4,84 | **4,80** | dc_f4 | 60 |
| F5 | 6,96 | **6,74** | dc_f5 | 418 |

O preço é a robustez. Com sorteio, as vitórias com 3★ caem (F3 43%, F4 43%, F5 34%), porque a rede copia uma sequência exata e qualquer desvio a tira do plano. Pelo critério de aceite (a gulosa conferida no Godot), as três ficam com as redes novas.

Tempos finais: **F1 2,45 · F2 3,49 · F3 2,83 · F4 4,80 · F5 6,74 min**, todos com 3★ e 20 vidas. Para descer mais, é preciso achar planos melhores na busca: com a clonagem, o tempo da rede agora é exatamente o tempo do plano.
