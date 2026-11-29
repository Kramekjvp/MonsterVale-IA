# M8: Fase 2 (level_02)

## Resultado

**Fase 2 dominada** pelo critério da decisão 12 (`resultados/m8/level_02_rede.md`):

| Agente | Partidas | Vitórias | 3★ | Vidas (média) |
|---|---|---|---|---|
| rede gulosa | 1 | 100% | 100% | 18 |
| rede sorteada | 100 | 99% | **97%** (mínimo 80%) | 17,7 |
| rede gulosa, perturbada | 10 | 100% | 10% | 13 |
| melhor humano | 1 | 100% | 100% | 19 |

A partida gulosa repetida no próprio Monstervale (`capturar_partidas.gd`) vence com 18 vidas e nenhum clique falho. Vídeos em `resultados/m8/`: `rede_level_02.mp4` e `rede_level_02_4x.mp4`.

O caminho até aqui foi longo: **só PPO não resolveu a Fase 2**. Quem resolveu foi **imitar uma partida humana e depois refinar com PPO**. A rede final saiu de `resultados/m6/level_01_rede_1M.pt` (a rede da Fase 1, como pede a decisão 13), imitou a partida humana 3★ `partida_2026-11-06_17-02-07_level_02.json` e treinou mais 61 mil passos de PPO.

Ponto fraco honesto: na variante perturbada (tempos ±10%, ±1 monstro), a gulosa ainda vence sempre, mas só tira 3★ em 1 de 10. A rede aprendeu bem *esta* fase, não a ideia geral.

## A história, treino por treino

| Treino | O que mudou | Passos | Melhor resultado |
|---|---|---|---|
| `f2_transf_derrota_fixa` | PPO da rede F1, derrota = −1 fixo | 362k | retorno preso em −2: toda derrota valia o mesmo |
| `f2_transf` | derrota graduada (decisão 7 revista) | 215k | ~11,7 de 12 ondas, 0 vitórias, só guerreiros |
| `f2_zero` | mesmo, do zero | ~400k | mesmo platô, ~5× mais devagar |
| `f2_bloqueio` | guerreiro proibido em 25% das partidas | 240k | trocou guerreiro por arqueiro, não por mago |
| `f2_novidade` | bônus por composição de exército nova | 1,31M | mago aparece; gulosa venceu 1★ uma vez; 0 vitórias na janela |
| `f2_tardio` | 30% das partidas começam numa construção salva (onda ≥ 7) | 445k | voltou a só guerreiros |
| `f2_entropia` | entropia 0,02 + bônus de novidade | 245k | entropia sobe, mas o mago some de novo |
| imitação | copiar a partida humana 3★ | 111 épocas | **gulosa 3★**, sorteada 93% vitórias, 43% 3★ |
| `f2_imitacao_ppo` | PPO a partir da imitação, com perda auxiliar de imitação | 61k | **dominada** (97% 3★) |

### 1. Derrota fixa: sem gradiente

Com derrota = −1 fixo, toda partida perdida valia cerca de −2, morresse na onda 3 ou na 11. No começo do treino da Fase 2 a rede só perde, então não havia diferença a aprender: o `f2_transf_derrota_fixa` ficou 362 mil passos com o retorno parado em −2. A derrota graduada (−ondas que faltavam ÷ total) deu o degrau que faltava (decisão 7, revista em 2026-11-19).

### 2. Transferência × do zero

Partindo da rede da Fase 1, o PPO chega ao platô de ~11,7 ondas em ~75 mil passos; do zero, em ~400 mil. A transferência ajuda (≈5× mais rápido), mas os dois param no **mesmo** lugar: só guerreiros, perdendo nas últimas ondas.

### 3. O platô dos guerreiros

As vitórias humanas usam 3–5 magos (dano em área) melhorados numa casa-chave. O mago é caro e só compensa depois de várias melhorias; o guerreiro é barato e rende logo. O PPO acha o guerreiro e fica nele: é um ótimo local com horizonte curto.

Diagnóstico de 30 partidas sorteadas (`f2_novidade`, 921 mil passos):

- **as ondas 1–11 eram idênticas nas 30 partidas**: a política "sorteada" já era praticamente determinística; só a construção antes da onda 12 variava;
- a onda 9 (slimes que se dividem em dois ao morrer) levava 7 vidas em todas, e a rede chegava à onda 12 com 7 vidas;
- antes da onda 12 ela **vendia** ~5 unidades e perdia na última onda.

### 4. Três tentativas de exploração, o mesmo fim

- **Bloqueio de classe** (guerreiro proibido numa fração das partidas): nas partidas bloqueadas a rede trocou guerreiro por arqueiro. Nas livres, mago ~0.
- **Bônus de novidade por contagem**: recompensa extra β/√N(composição) ao chamar uma onda com uma composição de exército pouco vista, só no cálculo das vantagens (GAE). Funcionou como exploração: o mago apareceu (até 1,9 por partida), a média passou do platô, e a gulosa venceu 1★ uma vez. Mas não segurou: sem vitórias na janela, o mago ia e voltava.
- **Entropia maior** (0,02): a entropia subiu, mas é medida sobre ~1980 ações; a maior parte vai para variar a *casa*, não a *classe*. As partidas continuaram quase idênticas até a onda 9.
- **Currículo de início tardio** (partidas que começam numa construção salva perto do fim): sem bônus, a rede praticou o final com o exército de guerreiros que já tinha e reforçou os guerreiros.

A lição: exploração genérica não acha uma estratégia que só paga depois de uma sequência longa e específica (mago → várias melhorias na mesma casa → sobrevive à onda 9 → ...). Uma pista de direção valia mais que mais ruído.

### 5. Imitação: a pista que faltava

`monstervale_ia/imitacao.py` repete as partidas humanas da level_02 no ambiente por fase de construção: as ações com `wave = w` são feitas na construção antes de chamar a onda w+1 (o que o humano fez no meio da onda fica adiado). Das 5 partidas humanas que terminaram, a 17-02-07 continua 3★ no ambiente (18 vidas, 12 ações, nenhuma inválida). As outras perdem ou caem para 1★, porque dependiam de agir no meio da onda.

Isso também responde a uma dúvida da decisão 4: **dá para tirar 3★ na Fase 2 decidindo só entre ondas**.

A imitação (entropia cruzada da ação humana sobre os logits mascarados, mais o valor aprendendo o retorno da demonstração) leva 111 épocas para acertar 100% dos 24 passos. A gulosa da rede imitada repete a vitória 3★. A sorteada já vence 93% e tira 3★ em 43%.

Só usei a demonstração 3★: com a de 1★ junto, as duas se contradizem logo no começo (guerreiro em (3,3) numa, (2,3) na outra) e a gulosa seguia a pior.

### 6. PPO a partir da imitação

`treinar_fase.py --partir-de rede_imitada.pt --imitacao-coef 0.5 --imitacao-ate 0.5`: o PPO normal mais uma perda auxiliar que mantém a rede perto da demonstração, com peso caindo de 0,5 a 0 na primeira metade do treino. Em 61 mil passos (10 minutos) a janela de treino chegou a 96,5% de 3★ e o treino parou sozinho.

Por que funcionou tão rápido: a imitação põe a rede *dentro* da bacia da boa estratégia. Dali, o PPO só precisa tornar a política robusta às variações do próprio sorteio, o que ele faz bem. O que o PPO não fazia era *achar* a bacia.

## Lições de engenharia

- **Memória commit do Windows.** Dois treinos noturnos se perderam: um por reinício do Windows Update, outro porque os 24 processos filhos importavam o PyTorch e o commit da máquina esgotou. Agora os filhos não importam torch (~0,38 GB cada) e um filho que morre gera erro claro em vez de travar. Antes de treino longo: suspensão desligada e Windows Update pausado.
- **Média errada esconde estagnação.** `partida/onda` é uma média por atualização, não por partida; a "média das últimas 200" que eu usava pegava ~77 atualizações e escondeu o platô. Use as últimas 10 atualizações.
- **O checkpoint é sobrescrito.** A rede do `f2_novidade` que venceu 1★ no passo 798k se perdeu: `melhor_rede.pt` só muda com vitória na janela. Para treinos exploratórios, vale guardar a rede quando a avaliação gulosa melhora.

## Ferramentas novas

- `--bloquear CLASSE --fracao-bloqueio X` (ambiente), métricas `partida/colocou_*`, `livre/colocou_*`, `avaliacao/colocou_*`.
- `--bonus-novidade B --bonus-ate F`: bônus de novidade por contagem de composição.
- `--inicio-tardio X --onda-inicio K --max-instantaneos M`: currículo de início tardio, métricas `tardia/*`.
- `ferramentas/imitar.py` e `--imitacao-coef C --imitacao-ate F --imitacao-estrelas K`: imitação e perda auxiliar.

Com tudo desligado (padrão), o treino é bit a bit igual ao de antes: cada uma dessas mudanças tem teste com hash dourado medido no código anterior.
