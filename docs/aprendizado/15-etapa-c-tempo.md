# Etapa C: vencer sem perder vidas, o mais rápido possível

**Resultado na Fase 1:** a rede passou de 7,36 min para **3,74 min**, com 3★ e 20 vidas. São −49% de tempo. A avaliação oficial usou 100 partidas sorteadas: 99% com 3★, 19,8 vidas e 3,75 min. A partida foi repetida no Godot e venceu com 20 vidas, sem nenhum clique falho.

## O que tentamos, em ordem

| Tentativa | Gulosa | O que aprendemos |
|---|---|---|
| C1: recompensa de tempo (−0,1 × tempo ÷ tempo da M8) e bônus de 0,25 sem perder vidas | 7,28 min | Partindo da rede antiga, o PPO só ajusta detalhes |
| C2: decidir também no fim do surgimento (ação "esperar"), rede expandida e destilada | 7,31 min | A rede nunca chama cedo, porque a destilação deixou p(esperar) = 0,9998 |
| C2 com alvo de esperar em 0,8, para forçar a exploração | 7,25 min | Chamar cedo ao acaso derruba as 3★ para 45%; o PPO aprende a nunca chamar cedo |
| Imitação auxiliar da partida humana de 5,2 min (peso 0,3, só até a metade do treino) | 7,05 min | Ajuda pouco: a rede acerta 96% das ações da demonstração, mas joga do jeito dela |
| **Clonar a partida humana e depois PPO** | **3,74 min** | Funcionou em 30 mil passos |

## Por que chamar cedo não era o caminho

Medimos chamando cedo uma onda de cada vez na partida gulosa da rede. Em 8 das 11 ondas a rede perdeu de 1 a 7 vidas, e cada chamada economizava só 15 a 30 s. A defesa da rede aguentava exatamente uma onda por vez.

A partida humana de 5,2 min **não sobrepõe nenhuma onda**. Mesmo assim, repetida no ambiente, ela termina em 4,0 min: as ondas duram 15 a 25 s, contra cerca de 37 s na rede. O tempo vinha de **onde e como construir**, que define quanto cada onda leva para morrer. Chamar cedo não era o que importava.

A partida humana de 2,8 min não serviu: foi jogada numa versão antiga do jogo, com o arqueiro a 50 de ouro (hoje custa 65), e perde quando repetida.

## Por que a clonagem funcionou e a imitação auxiliar não

O PPO só melhora **perto** da política atual: o recorte (`recorte` 0,2) e a entropia baixa limitam cada passo. A estratégia humana é uma construção completamente diferente, e nenhum ajuste pequeno leva da construção da rede à humana. Com a imitação como perda auxiliar, a rede acertava as ações nos estados da demonstração, mas nos estados dela, que são outros, continuava jogando como antes.

A clonagem de comportamento põe a rede **dentro** da estratégia humana: ela joga a partida inteira como o humano, em 4,01 min com 18 vidas. A partir daí, o problema do PPO é pequeno: salvar as 2 vidas perdidas na onda 3, onde uma melhoria humana feita no meio da onda acontecia tarde na repetição. Com o bônus de partida perfeita e o portão de 20 vidas, ele achou o ajuste e ainda ganhou alguns segundos.

## Como reproduzir (F1)

1. `ferramentas/demo_humana_c2.py level_01 jogo/tests/fixtures/partidas/partida_2026-11-06_13-21-26_level_01.json --saida demo.pt`
2. Clonar: `imitacao.treinar_imitacao(rede, demos, epocas=500, coef_valor=0.5, parar_em_acuracia=1.0)`, sobre uma rede C2 da F1. Desta vez foi um script avulso, que ainda vai virar ferramenta.
3. `treinar_fase.py --fase level_01 --decidir-no-surgimento --partir-de <clonada> --passos 300000 --entropia 0.01 --peso-tempo 0.1 --tempo-referencia 441.9 --bonus-perfeita 0.25 --portao-tres-estrelas 0.95 --portao-vidas 20 --demos demo.pt --imitacao-coef 0.1 --imitacao-ate 0.3`

Os resultados estão em `resultados/c2/`. O vídeo e uma cópia da rede ficam no D:, por causa do espaço.

## Próximo passo

A **C3**, decisão por ouro, foi aprovada em 2026-12-01. Nas partidas humanas vencedoras, 107 melhorias foram feitas no meio da onda e só 28 entre ondas; a rede só decide com o campo limpo ou no fim do surgimento. Antes da C3, vale aplicar a receita "clonar a melhor partida humana válida e depois PPO" às Fases 2 a 5.

## C3: decidir por ouro (implementação)

- `AmbienteMonstervale(decidir_no_surgimento=True, decidir_por_ouro=True)`: durante a onda o ambiente também para
  quando o ouro passa a pagar um colocar/melhorar que não pagava no último ponto de decisão (`max_pontos_ouro`=6 por
  onda, `intervalo_min_ouro`=120 quadros). A checagem compara o ouro com o menor custo ainda não pago
  (`_limiar_ouro`), sem refazer a máscara. Mesmas 1982 ações e globais da C2.
- Demonstração: `imitacao.demonstracao_humana_c3` (e `demo_humana_c2.py --modo c3`) aplica cada registro humano quando o
  instante relativo à própria onda já passou. Clonagem: `ferramentas/clonar_demo.py`.
- O modo vem da flag `--decidir-por-ouro`, da config do `.pt` (`decidir_por_ouro`) ou do `ambiente.json` do treino.
- Limite do critério: a parada só acontece quando a máscara CRESCE. Um registro humano de algo que já era pagável no
  ponto anterior não ganha ponto de decisão no instante dele e só é aplicado no ponto seguinte.

### `ganho_ouro_parada` e o diagnóstico de teto

- `ganho_ouro_parada=X` (padrão 0, desligado): além de "a máscara cresce", o ambiente também para quando o ouro
  subiu >= X desde o ponto de decisão de onde saiu. Continuam valendo `max_pontos_ouro` e `intervalo_min_ouro`.
- Teto medido com X=1, 200 paradas e intervalo 30: as partidas humanas F2 e F3 ainda perdem e F4/F5 ficam em 1★.
  O gargalo não são os pontos de decisão: o humano espera entre limpar o campo e chamar a onda, e o ambiente
  (tempo parado fora da onda) não tem ação de esperar. Rodando a espera do humano antes de cada chamada, F2 passou a
  vencer (2★, 13 vidas). Uma ação de esperar com custo de tempo é a decisão de projeto pendente.

### Exportação para o Godot (chamadas sobrepostas)

O `recorded_player.gd` anota `_started[n]` um quadro DEPOIS da chamada. Chamada com campo limpo usa `started_at(n)`
direto; chamada com a onda anterior ainda em campo usa `_started[n-1] + started_at(n) - started_at(n-1)`. Por isso
`salvar_relatorio` desloca o `started_at` das ondas sobrepostas (−1/60 s por elo da cadeia) e ajusta o `time` das
ações de cada onda para compensar. Coberto por `testes/test_repeticao_godot.py` (lento, usa o Godot de verdade).

## Resultados C3 nas Fases 2 a 5 (PPO C3 a partir das redes M8, sem demonstrações)

| Fase | M8 / referência | C3 (gulosa) | Sorteada 3★ | Conferido no Godot |
|---|---|---|---|---|
| F2 | — | 4,31 min, 20 vidas (−23%) | passa | sim |
| F3 | — | 5,58 min (−12%) | passa | sim |
| F4 | — | 9,92 min, 20 vidas (−2,9%) | passa | sim |
| F5 | 10,68 min, 19 vidas | **10,21 min, 20 vidas (−4,4%)** | 92% (ref. 89%) | sim, 10,21 min, 20 vidas |

A F5 precisou de duas rodadas. A destilação mais apertada (128 partidas, KL-alvo 5e-5) só perdia 5 pp de 3★. O primeiro PPO (300 mil passos) terminou com a gulosa perfeita, mas a sorteada em 80% de 3★, abaixo do portão, e a curva ainda subia. Um segundo PPO partindo da rede final (`c3_f5b`, semente 2) passou no portão.

A F1 foi além com a etapa D (busca → clonar → PPO): 2,45 min. Veja o doc 16.
