"""Ambiente Gymnasium do Monstervale, no modo "por fase de construção" (decisão 4).

Como a rede joga
----------------
O tempo para entre as ondas. A cada passo do ambiente, a rede escolhe UMA ação:

- posicionar uma classe numa célula, melhorar ou dispensar o humano de uma
  célula: o tempo NÃO anda, a recompensa é 0 e a rede escolhe de novo;
- chamar a onda: a simulação roda (a 1/60 s por quadro) até a onda acabar
  (campo limpo) ou a partida terminar, e a rede recebe a recompensa da onda.

Para não ficar construindo para sempre, depois de ``max_acoes_por_construcao``
ações a única ação permitida é chamar a onda.

Ações (decisão 5): lista plana de ``9 × 220 + 1 = 1981`` posições
---------------------------------------------------------------------
``indice = tipo × 220 + y × 20 + x``, com tipo 0..6 = posicionar a classe
CLASSES[tipo], 7 = melhorar, 8 = dispensar; o último índice (1980) é chamar a
onda. A máscara (``action_masks()``) diz quais são válidas agora. Essa ordem
"tipo × célula" é a mesma da saída convolucional da rede: um mapa 20×11 de
notas por tipo de ação, achatado.

Estado (decisão 6)
------------------
``grid``: 12 canais 11×20 (construível, caminho, progresso na rota, rota da
próxima onda, classe do humano one-hot ×7, nível/3).
``global``: ouro, vidas, ondas, composição da próxima onda, classes liberadas,
custos, bônus de chamar agora e ações restantes nesta construção.

Recompensa (decisão 7)
----------------------
Por onda: −(vidas perdidas ÷ vidas iniciais). No fim: vitória +1 e +0,5 por
estrela. Derrota graduada: o termo final é ``derrota × (ondas que faltavam ÷
total de ondas)``. ``Simulacao.ondas_iniciadas()`` é 1-based no momento da derrota
(a onda chamada já conta, e só se chama uma por vez), então perder na onda N
deixa N−1 vencidas e faltavam ``total − N + 1``: perder na onda 1 vale o peso
inteiro (−1) e perder na última vale ``derrota ÷ total``. Assim durar mais
sempre é melhor, mesmo sem vencer. Nada por abates nem por ouro.

Parcelas de rapidez (etapa C1, desligadas por padrão): a cada chamada de onda
entra −``tempo`` × (segundos de jogo daquela onda ÷ ``tempo_referencia``). Vale
também na derrota e no truncamento, pois é proporcional ao tempo jogado; numa
partida que começa de um instantâneo (início tardio) só conta o que foi jogado
depois dele. Na vitória SEM perder nenhuma vida (vidas == vidas iniciais) entra
ainda ``perfeita``. Com ``tempo_referencia`` = duração da partida, o tempo soma
no máximo −``tempo`` (0,1 nos pesos do plano). Esse ganho máximo vale menos que
perder a primeira vida (0,05 da vida + 0,25 de bônus perfeita = 0,3): a rede
nunca deve trocar segurança por pressa.

Decidir no fim do surgimento (etapa C2, ``decidir_no_surgimento=True``, desligado por padrão)
---------------------------------------------------------------------------------------------
Desligado, "chamar onda" roda até o campo limpar, como descrito acima. Ligado, a rede também
decide quando a onda TERMINA DE SURGIR (``pode_chamar_onda()`` fica verdadeiro com monstros
ainda em campo), como o humano faz. O fluxo de "chamar onda" passa a ser: a simulação roda
quadro a quadro até a partida acabar, OU o campo limpar (construção normal; se o campo limpa e o
surgimento acaba no mesmo quadro, vale o campo limpo), OU o surgimento acabar com monstros em
campo (ponto de decisão do MEIO DA ONDA). Se não sobra onda para chamar (a última já foi
chamada), não há ponto do meio: roda até o fim.

No meio da onda o contador de ações por construção zera e a máscara permite posicionar,
melhorar e dispensar (ouro e regras do jogo), chamar a próxima onda (com o bônus de chamada
antecipada do jogo; roda até o próximo ponto) e ``ACAO_ESPERAR`` (roda até o campo limpar, sem
parar em outro ponto do meio da onda, e volta à construção normal). Depois de
``max_acoes_por_construcao`` ações só restam chamar e esperar. Esperar fora do meio da onda é
sempre proibido (inclusive na construção com campo limpo). Ações que rodam tempo (chamar e
esperar) pagam a recompensa de sempre sobre o trecho rodado; as de construção valem 0.

Ligado: ``action_space = Discrete(N_ACOES + 1)`` (``ACAO_ESPERAR = N_ACOES = 1981``, máscara de
1982 posições) e o vetor ``global`` ganha 3 valores no FIM: monstros vivos em campo ÷
ESCALA_MONSTROS, progresso na rota do monstro mais avançado (0 a 1; 0 sem monstros) e 1.0 se
o ambiente está num ponto do meio da onda (senão 0.0). ``info["meio_de_onda"]`` existe sempre
(False desligado). Instantâneos de início tardio só são capturados na construção com campo
limpo. As ações do meio da onda entram no relatório com o tempo real da simulação.

Decidir por ouro (etapa C3, ``decidir_por_ouro=True``, exige a C2; desligado por padrão)
----------------------------------------------------------------------------------------
Os humanos melhoram no MEIO da onda, quando o ouro dos abates paga. Ligado, a onda em andamento
também PARA quando o ouro passa a pagar uma ação de colocar ou melhorar que não pagava no último
ponto de decisão (o conjunto de ações de construção da máscara cresce). Limites: no máximo
``max_pontos_ouro`` paradas por onda (padrão 6; o contador zera a cada chamada) e ``intervalo_min_ouro``
quadros desde o último ponto de decisão (padrão 120). Nesses pontos ``info["meio_de_onda"]`` é True,
o contador de ações zera e valem construir, melhorar, dispensar, esperar (roda até o próximo ponto:
ouro, fim do surgimento ou campo limpo) e chamar (só se a máscara permitir). Mesmos globais e mesmas
1982 ações da C2. A parada por ouro vale também na última onda (onde não há mais o que chamar).
A checagem é uma comparação por quadro do ouro com o menor custo ainda não pago (``_limiar_ouro``),
sem refazer a máscara.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from monstervale_ia.dados_jogo import carregar_catalogo, carregar_fase
from monstervale_ia.mapa import Mapa
from monstervale_ia.relatorio import Relatorio
from monstervale_ia.simulacao import Simulacao

PASSO = 1.0 / 60.0
COLUNAS, LINHAS = 20, 11
CELULAS = COLUNAS * LINHAS
CLASSES = ["archer", "warrior", "mage", "spearman", "druid", "monk", "rogue"]
MONSTROS = [
    "goblin", "goblin_fast", "goblin_shield", "skeleton", "skeleton_knight",
    "slime", "slime_king", "slime_medium", "slime_small", "wolf",
]
TIPO_MELHORAR = len(CLASSES)  # 7
TIPO_DISPENSAR = len(CLASSES) + 1  # 8
TIPOS_POR_CELULA = len(CLASSES) + 2  # 9
ACAO_CHAMAR = TIPOS_POR_CELULA * CELULAS  # 1980
N_ACOES = ACAO_CHAMAR + 1  # 1981
ACAO_ESPERAR = N_ACOES  # 1981: só existe com decidir_no_surgimento

CANAIS = [
    "construivel", "caminho", "progresso_rota", "rota_proxima_onda",
    *[f"classe_{c}" for c in CLASSES], "nivel",
]
N_GLOBAL = 1 + 1 + 1 + len(MONSTROS) + len(CLASSES) + len(CLASSES) + 1 + 1  # 29
N_GLOBAL_SURGIMENTO = 3  # a mais, no fim, com decidir_no_surgimento

# Escalas para deixar os números perto de [0, 1] (redes aprendem melhor assim).
ESCALA_OURO = 1000.0
ESCALA_MONSTROS = 50.0
ESCALA_CUSTO = 100.0
ESCALA_BONUS = 10.0
QUADROS_MAXIMOS_POR_ONDA = 60 * 60 * 10  # 10 minutos de jogo: só uma trava de segurança


@dataclass(frozen=True)
class Recompensas:
    vitoria: float = 1.0
    por_estrela: float = 0.5
    # Peso da derrota: o termo final é derrota × (ondas que faltavam ÷ total de ondas),
    # ou seja, derrota na onda 1 vale o peso inteiro e derrota tardia vale bem menos.
    derrota: float = -1.0
    # Tempo (etapa C1): a cada chamada de onda entra −tempo × (segundos de jogo da onda ÷ tempo_referencia).
    # Com tempo = 0 ou tempo_referencia = 0 a parcela fica desligada.
    tempo: float = 0.0
    tempo_referencia: float = 0.0  # segundos
    # Bônus de vitória sem perder nenhuma vida (vidas == vidas iniciais).
    perfeita: float = 0.0


def acao_para_texto(acao: int) -> str:
    """Descrição legível de uma ação (para depurar e para relatórios)."""
    if acao == ACAO_CHAMAR:
        return "chamar onda"
    if acao == ACAO_ESPERAR:
        return "esperar o campo limpar"
    tipo, celula = divmod(acao, CELULAS)
    y, x = divmod(celula, COLUNAS)
    if tipo < len(CLASSES):
        return f"posicionar {CLASSES[tipo]} em ({x},{y})"
    return f"{'melhorar' if tipo == TIPO_MELHORAR else 'dispensar'} ({x},{y})"


def indice_acao(tipo: int, x: int, y: int) -> int:
    return tipo * CELULAS + y * COLUNAS + x


class AmbienteMonstervale(gym.Env):
    metadata = {"render_modes": ["ansi"]}

    def __init__(
        self,
        fase: str = "level_01",
        max_acoes_por_construcao: int = 10,
        recompensas: Recompensas = Recompensas(),
        gravar: bool = False,
        render_mode: str | None = None,
        bloqueio: tuple[str, ...] = (),
        fracao_bloqueio: float = 0.0,
        inicio_tardio: float = 0.0,
        onda_inicio_tardio: int = 9,
        max_instantaneos: int = 16,
        decidir_no_surgimento: bool = False,
        decidir_por_ouro: bool = False,
        max_pontos_ouro: int = 6,
        intervalo_min_ouro: int = 120,
        ganho_ouro_parada: int = 0,
    ) -> None:
        if decidir_por_ouro and not decidir_no_surgimento:
            raise ValueError("decidir_por_ouro exige decidir_no_surgimento=True")
        if max_pontos_ouro < 0 or intervalo_min_ouro < 0 or ganho_ouro_parada < 0:
            raise ValueError("max_pontos_ouro, intervalo_min_ouro e ganho_ouro_parada devem ser >= 0")
        if not 0.0 <= inicio_tardio <= 1.0:
            raise ValueError(f"inicio_tardio deve estar em [0, 1], veio {inicio_tardio}")
        if onda_inicio_tardio < 1 or max_instantaneos < 1:
            raise ValueError("onda_inicio_tardio e max_instantaneos devem ser >= 1")
        desconhecidas = [c for c in bloqueio if c not in CLASSES]
        if desconhecidas:
            raise ValueError(f"classe(s) de bloqueio desconhecida(s): {desconhecidas}; use {CLASSES}")
        self.fase = fase
        self.decidir_no_surgimento = bool(decidir_no_surgimento)
        self._meio_de_onda = False  # parado num ponto de decisão do meio da onda?
        self.decidir_por_ouro = bool(decidir_por_ouro)
        self.max_pontos_ouro = int(max_pontos_ouro)
        self.intervalo_min_ouro = int(intervalo_min_ouro)
        self.ganho_ouro_parada = int(ganho_ouro_parada)  # 0 desliga: para também quando o ouro sobe >= X
        self._paradas_ouro = 0  # paradas por ouro já feitas na onda atual
        self.bloqueio = tuple(bloqueio)
        self.fracao_bloqueio = float(fracao_bloqueio)
        # Composição do exército no momento da última chamada de onda (-1 se o último passo não foi
        # chamada). O reset NÃO mexe: o autoreset do mesmo passo ainda precisa ler o valor.
        self.composicao_chamada = -1
        self.max_acoes_por_construcao = max_acoes_por_construcao
        # Início tardio (currículo): com gravar=True fica desligado, o relatório precisa da partida inteira.
        self.inicio_tardio = 0.0 if gravar else float(inicio_tardio)
        self.onda_inicio_tardio = int(onda_inicio_tardio)
        self.max_instantaneos = int(max_instantaneos)
        self._instantaneos: list[tuple[Simulacao, int]] = []  # (simulação, quadro) de fases de construção tardias
        self._tardia = False  # esta partida começou de um instantâneo?
        self._onda_inicial = 1
        self._memo_estatico: dict[int, Any] | None = None
        self.recompensas = recompensas
        self.gravar = gravar
        self.render_mode = render_mode
        self._catalogo = carregar_catalogo()
        self._dados_fase = carregar_fase(fase)
        self.mapa = Mapa.carregar(fase)
        self._canais_fixos, self._celulas_rotas = self._preparar_mapa()
        self._classes_liberadas = np.array(
            [c in self._dados_fase["classes"] for c in CLASSES], dtype=np.float32
        )
        # Exploração forçada: classes bloqueáveis (só as liberadas na fase) e a vigente na partida.
        self._candidatas_bloqueio = [
            CLASSES.index(c) for c in dict.fromkeys(bloqueio) if self._classes_liberadas[CLASSES.index(c)]
        ]
        self._liberadas_partida = self._classes_liberadas
        self._bloqueada: int | None = None
        self._colocou = np.zeros(len(CLASSES), dtype=int)
        self._custos = np.array(
            [float(self._catalogo["units"][c]["levels"][0]["cost"]) for c in CLASSES], dtype=np.float32
        )

        n_acoes = N_ACOES + 1 if self.decidir_no_surgimento else N_ACOES
        n_global = N_GLOBAL + (N_GLOBAL_SURGIMENTO if self.decidir_no_surgimento else 0)
        self.action_space = spaces.Discrete(n_acoes)
        self.observation_space = spaces.Dict({
            "grid": spaces.Box(0.0, 1.0, shape=(len(CANAIS), LINHAS, COLUNAS), dtype=np.float32),
            "global": spaces.Box(0.0, np.inf, shape=(n_global,), dtype=np.float32),
        })

        self.sim: Simulacao | None = None
        self.relatorio: Relatorio | None = None
        self.quadro = 0
        self._acoes_nesta_construcao = 0
        self.historico: list[tuple[int, int]] = []  # (quadro, ação): reproduz a partida inteira

    # --- API do Gymnasium -------------------------------------------------------

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)  # o jogo é determinístico; a semente só vale para quem sorteia ações
        # Só com inicio_tardio > 0 o gerador é consumido: com 0 o ambiente é idêntico ao de antes.
        tardia = self.inicio_tardio > 0.0 and self.np_random.random() < self.inicio_tardio and bool(self._instantaneos)
        self._tardia = tardia
        self._onda_inicial = 1
        if tardia:
            sim, quadro = self._instantaneos[int(self.np_random.integers(len(self._instantaneos)))]
            self.sim = self._copiar(sim)
            self.quadro = quadro
            self._onda_inicial = self.sim.ondas_iniciadas() + 1
        else:
            self.sim = Simulacao(self._catalogo, self._dados_fase)
            self.quadro = 0
        self.sim.registrar_eventos = self.gravar
        self.relatorio = Relatorio(self.fase) if self.gravar else None
        self._acoes_nesta_construcao = 0
        self._meio_de_onda = False
        self._paradas_ouro = 0
        self.historico = []
        self._colocou = np.zeros(len(CLASSES), dtype=int)
        if tardia:
            # Partida tardia não sorteia bloqueio: já começa com o exército montado (que pode ter as
            # classes bloqueáveis) e a métrica tardia/* precisa de um jogo sem outra perturbação.
            self._bloqueada = None
            self._liberadas_partida = self._classes_liberadas
        else:
            self._sortear_bloqueio()
        return self._observacao(), self._info()

    def _sortear_bloqueio(self) -> None:
        """Decide (com o np_random do Gymnasium) se esta partida tem uma classe bloqueada e qual.

        Com fracao_bloqueio == 0 não consome o gerador: o ambiente fica idêntico ao de antes.
        """
        self._bloqueada = None
        self._liberadas_partida = self._classes_liberadas
        if self.fracao_bloqueio <= 0.0 or not self._candidatas_bloqueio:
            return
        if self.np_random.random() < self.fracao_bloqueio:
            self._bloqueada = self._candidatas_bloqueio[int(self.np_random.integers(len(self._candidatas_bloqueio)))]
            self._liberadas_partida = self._classes_liberadas.copy()
            self._liberadas_partida[self._bloqueada] = 0.0

    def step(self, acao: int):
        assert self.sim is not None, "chame reset() antes de step()"
        acao = int(acao)
        if not self.action_masks()[acao]:
            raise ValueError(f"ação inválida agora: {acao_para_texto(acao)}")
        self.historico.append((self.quadro, acao))
        # Os humanos só mudam durante a onda por morte e respawn: o exército que ENFRENTA a onda
        # é o de antes da chamada.
        self.composicao_chamada = self._composicao() if acao == ACAO_CHAMAR else -1

        if acao != ACAO_CHAMAR and acao != ACAO_ESPERAR:
            self._construir(acao)
            self._acoes_nesta_construcao += 1
            self._consumir_eventos()
            return self._observacao(), 0.0, False, False, self._info()

        vidas_antes = self.sim.vidas
        quadro_antes = self.quadro
        if acao == ACAO_CHAMAR:
            self.sim.chamar_onda()
            self._consumir_eventos()
        if acao == ACAO_CHAMAR:
            self._paradas_ouro = 0  # onda nova: o orçamento de paradas por ouro volta
        # C2: esperar nunca para em outro ponto do meio da onda; chamar para (se estiver ligado).
        # C3: esperar também para no fim do surgimento (se ele ainda não aconteceu) e nos pontos de ouro.
        parar_no_meio = self.decidir_no_surgimento and (
            acao == ACAO_CHAMAR or (self.decidir_por_ouro and not self.sim.pode_chamar_onda()))
        truncado = self._rodar_onda(parar_no_meio=parar_no_meio, parar_ouro=self.decidir_por_ouro)
        segundos = (self.quadro - quadro_antes) / 60.0
        self._acoes_nesta_construcao = 0

        recompensa = -(vidas_antes - self.sim.vidas) / self.sim.vidas_iniciais()
        if self.recompensas.tempo > 0 and self.recompensas.tempo_referencia > 0:
            recompensa -= self.recompensas.tempo * segundos / self.recompensas.tempo_referencia
        terminou = self.sim.estado != "playing"
        if self.sim.estado == "won":
            recompensa += self.recompensas.vitoria + self.recompensas.por_estrela * self.sim.estrelas()
            if self.sim.vidas == self.sim.vidas_iniciais():
                recompensa += self.recompensas.perfeita
        elif self.sim.estado == "lost":
            total = self.sim.total_ondas()
            faltavam = total - (self.sim.ondas_iniciadas() - 1)  # ondas_iniciadas é a da derrota (1-based)
            recompensa += self.recompensas.derrota * (faltavam / total)
        if (terminou or truncado) and self.relatorio is not None:
            self.relatorio.terminar(self.sim.estado, self.sim)
        if not (terminou or truncado) and not self._meio_de_onda:
            self._capturar_instantaneo(chamou=acao == ACAO_CHAMAR)
        return self._observacao(), float(recompensa), terminou, truncado, self._info()

    # --- Início tardio ------------------------------------------------------------

    def _copiar(self, sim: Simulacao) -> Simulacao:
        """Cópia profunda da simulação que compartilha os dados estáticos (catálogo, fase, rotas).

        Esses objetos nunca são alterados durante a partida (os testes conferem), então copiá-los
        só gastaria tempo e memória: cada instantâneo guarda apenas o que muda (humanos, ouro...).
        """
        if self._memo_estatico is None:
            memo: dict[int, Any] = {}

            def visitar(o: Any) -> None:
                if isinstance(o, (dict, list)) and id(o) not in memo:
                    memo[id(o)] = o
                    for v in (o.values() if isinstance(o, dict) else o):
                        visitar(v)

            visitar(self._catalogo)
            visitar(self._dados_fase)
            self._memo_estatico = memo
        memo = dict(self._memo_estatico)
        for rota in sim.rotas:  # imutáveis depois de criadas
            memo[id(rota)] = rota
        return copy.deepcopy(sim, memo)

    def _capturar_instantaneo(self, chamou: bool = True) -> None:
        """Guarda a fase de construção que começa agora, se for tardia (só de partidas completas).

        Só vale depois de uma chamada de onda; o ambiente fica na construção com o campo limpo.
        Não consome o gerador quando o reservatório ainda não está cheio.
        """
        if self.inicio_tardio <= 0.0 or self._tardia or self._bloqueada is not None or (self.composicao_chamada < 0 and chamou):
            return
        sim = self.sim
        if sim.ondas_iniciadas() + 1 < self.onda_inicio_tardio or not sim.pode_chamar_onda():
            return
        item = (self._copiar(sim), self.quadro)
        if len(self._instantaneos) < self.max_instantaneos:
            self._instantaneos.append(item)
        else:
            self._instantaneos[int(self.np_random.integers(self.max_instantaneos))] = item

    def action_masks(self) -> np.ndarray:
        """Quais ações são válidas agora (1981; 1982 com decidir_no_surgimento). Formato do MaskablePPO."""
        sim = self.sim
        mascara = np.zeros(self.action_space.n, dtype=bool)
        if sim is None or sim.estado != "playing":
            return mascara
        mascara[ACAO_CHAMAR] = sim.pode_chamar_onda()
        if self.decidir_no_surgimento:
            mascara[ACAO_ESPERAR] = self._meio_de_onda
        if self._acoes_nesta_construcao >= self.max_acoes_por_construcao:
            return mascara
        for k, classe in enumerate(CLASSES):
            if not self._liberadas_partida[k] or sim.ouro < sim.custo_humano(classe):
                continue
            for x, y in self.mapa.construiveis:
                if sim.humano_em((x, y)) is None:
                    mascara[indice_acao(k, x, y)] = True
        for humano in sim.humanos:
            x, y = humano.celula
            if humano.pode_melhorar() and sim.ouro >= humano.custo_melhoria():
                mascara[indice_acao(TIPO_MELHORAR, x, y)] = True
            mascara[indice_acao(TIPO_DISPENSAR, x, y)] = True
        return mascara

    def render(self) -> str | None:
        if self.render_mode != "ansi" or self.sim is None:
            return None
        return self.desenho()

    # --- Ações ------------------------------------------------------------------

    def _construir(self, acao: int) -> None:
        tipo, celula = divmod(acao, CELULAS)
        y, x = divmod(celula, COLUNAS)
        if tipo < len(CLASSES):
            ok = self.sim.posicionar(CLASSES[tipo], (x, y)) is not None
            if ok:
                self._colocou[tipo] += 1
        elif tipo == TIPO_MELHORAR:
            ok = self.sim.melhorar(self.sim.humano_em((x, y)))
        else:
            self.sim.dispensar(self.sim.humano_em((x, y)))
            ok = True
        # A máscara garante que só ações válidas chegam aqui; se falhar, é bug.
        assert ok, f"ação marcada como válida falhou: {acao_para_texto(acao)}"

    def _limiar_ouro(self) -> float:
        """Menor custo de colocar ou melhorar que o ouro de agora NÃO paga (inf se não há).

        Durante a onda o ouro só sobe: quando chega a esse custo, o conjunto de ações de construção
        permitidas pela máscara cresce. É uma conta barata (uma vez por trecho rodado), no lugar de
        refazer a máscara a cada quadro.
        """
        sim, ouro, menor = self.sim, self.sim.ouro, float("inf")
        if len(sim.humanos) < len(self.mapa.construiveis):
            for k, classe in enumerate(CLASSES):
                if self._liberadas_partida[k]:
                    custo = sim.custo_humano(classe)
                    if ouro < custo < menor:
                        menor = custo
        for humano in sim.humanos:
            if humano.pode_melhorar():
                custo = humano.custo_melhoria()
                if ouro < custo < menor:
                    menor = custo
        return menor

    def _rodar_onda(self, parar_no_meio: bool = False, parar_ouro: bool = False) -> bool:
        """Roda a simulação até a onda acabar. Devolve True se bateu na trava de tempo.

        Com ``parar_no_meio``, também para quando o surgimento acaba com monstros em campo e ainda
        há onda para chamar (ponto de decisão do meio da onda); o campo limpo tem prioridade.
        Com ``parar_ouro`` (etapa C3), também para quando o ouro passa a pagar uma ação de colocar ou
        melhorar que não pagava no ponto de decisão de onde saiu, respeitando ``max_pontos_ouro`` por
        onda e ``intervalo_min_ouro`` quadros entre paradas. Com ``ganho_ouro_parada`` = X > 0, também para
        quando o ouro subiu >= X desde o ponto de decisão de onde saiu.
        """
        self._meio_de_onda = False
        self._acoes_nesta_construcao = 0
        limiar = self._limiar_ouro() if parar_ouro and self._paradas_ouro < self.max_pontos_ouro else float("inf")
        quadro_decisao = self.quadro
        ouro_decisao = self.sim.ouro
        ganho = self.ganho_ouro_parada if parar_ouro else 0
        for _ in range(QUADROS_MAXIMOS_POR_ONDA):
            self.sim.passo(PASSO)
            self.quadro += 1
            self._consumir_eventos()
            if self.sim.estado != "playing" or self.sim.campo_limpo():
                return False
            if parar_no_meio and self.sim.pode_chamar_onda():
                self._meio_de_onda = True
                return False
            if ((self.sim.ouro >= limiar or (ganho > 0 and self.sim.ouro - ouro_decisao >= ganho))
                    and self.quadro - quadro_decisao >= self.intervalo_min_ouro
                    and self._paradas_ouro < self.max_pontos_ouro):
                self._paradas_ouro += 1
                self._meio_de_onda = True
                return False
        return True

    def _consumir_eventos(self) -> None:
        if self.relatorio is not None:
            self.relatorio.consumir(self.sim.esvaziar_eventos(), self.sim)

    # --- Observação -------------------------------------------------------------

    def _preparar_mapa(self) -> tuple[np.ndarray, list[set]]:
        fixos = np.zeros((3, LINHAS, COLUNAS), dtype=np.float32)
        for x, y in self.mapa.construiveis:
            fixos[0, y, x] = 1.0
        celulas_rotas = []
        for i in range(len(self.mapa.rotas)):
            celulas = self.mapa.celulas_da_rota(i)
            celulas_rotas.append(set(celulas))
            for j, (x, y) in enumerate(celulas):
                fixos[1, y, x] = 1.0
                # 0 na entrada → 1 na vila; onde as rotas se juntam, vale o maior
                fixos[2, y, x] = max(fixos[2, y, x], j / max(len(celulas) - 1, 1))
        return fixos, celulas_rotas

    def _observacao(self) -> dict[str, np.ndarray]:
        sim = self.sim
        grid = np.zeros((len(CANAIS), LINHAS, COLUNAS), dtype=np.float32)
        grid[0:3] = self._canais_fixos
        for indice in sim.rotas_proxima_onda():
            for x, y in self._celulas_rotas[indice]:
                grid[3, y, x] = 1.0
        for humano in sim.humanos:
            x, y = humano.celula
            grid[4 + CLASSES.index(humano.tipo), y, x] = 1.0
            grid[4 + len(CLASSES), y, x] = humano.nivel / 3.0

        previa = sim.previa_proxima_onda()
        globais = np.concatenate([
            [sim.ouro / ESCALA_OURO,
             sim.vidas / sim.vidas_iniciais(),
             sim.ondas_iniciadas() / sim.total_ondas()],
            [previa.get(m, 0) / ESCALA_MONSTROS for m in MONSTROS],
            self._liberadas_partida,
            self._custos / ESCALA_CUSTO,
            [sim.bonus_chamada_antecipada() / ESCALA_BONUS,
             (self.max_acoes_por_construcao - self._acoes_nesta_construcao) / self.max_acoes_por_construcao],
        ])
        if self.decidir_no_surgimento:
            progresso = max(
                (min(m.distancia / m.comprimento_rota(), 1.0) for m in sim.monstros if m.comprimento_rota() > 0),
                default=0.0,
            )
            globais = np.concatenate([
                globais,
                [len(sim.monstros) / ESCALA_MONSTROS, progresso, 1.0 if self._meio_de_onda else 0.0],
            ])
        globais = globais.astype(np.float32)
        return {"grid": grid, "global": globais}

    def _composicao(self) -> int:
        """Máscara de bits das combinações (classe, nível) presentes: bit = índice da classe × 3 + (nível − 1)."""
        bits = 0
        for humano in self.sim.humanos:
            bits |= 1 << (CLASSES.index(humano.tipo) * 3 + humano.nivel - 1)
        return bits

    def _info(self) -> dict[str, Any]:
        sim = self.sim
        colocou = {f"colocou_{c}": int(self._colocou[k]) for k, c in enumerate(CLASSES) if self._classes_liberadas[k]}
        return {
            "fase": self.fase,
            "quadro": self.quadro,
            "onda": sim.ondas_iniciadas(),
            "vidas": sim.vidas,
            "ouro": sim.ouro,
            "estado": sim.estado,
            "meio_de_onda": self._meio_de_onda,
            **({"paradas_ouro": self._paradas_ouro} if self.decidir_por_ouro else {}),
            "estrelas": sim.estrelas() if sim.estado == "won" else 0,
            "bloqueio": 0.0 if self._bloqueada is None else 1.0,
            "composicao": self._composicao(),
            # Neutros (False, 1) quando a partida começou do início: assim as chaves existem sempre.
            "inicio_tardio": self._tardia,
            "onda_inicial": self._onda_inicial,
            **colocou,
        }

    # --- Visualização e gravação -------------------------------------------------

    def desenho(self) -> str:
        """O mapa em texto, com os humanos: letra da classe e nível (A2 = arqueiro nível 2)."""
        letras = {"archer": "A", "warrior": "G", "mage": "M", "spearman": "L", "druid": "D", "monk": "N", "rogue": "R"}
        linhas = self.mapa.desenho().split("\n")
        grade = [list(l) for l in linhas]
        for humano in self.sim.humanos:
            x, y = humano.celula
            grade[y + 1][x + 3] = letras[humano.tipo] if humano.nivel == 1 else str(humano.nivel)
        cabecalho = (
            f"{self.fase}  onda {self.sim.ondas_iniciadas()}/{self.sim.total_ondas()}  "
            f"vidas {self.sim.vidas}  ouro {self.sim.ouro}  ({self.sim.estado})"
        )
        return "\n".join([cabecalho, *("".join(l) for l in grade)])

    def salvar_relatorio(self, caminho: Path, para_repetir: bool = True) -> Path:
        """Grava a partida no formato do jogo (precisa de gravar=True).

        Com ``para_repetir``, ajusta os tempos para o jogador gravado do jogo
        (jogo/tests/e2e/recorded_player.gd) repetir a partida no mesmo quadro:
        ele anota o início de cada onda no passo SEGUINTE ao da chamada, e mede
        as ações a partir daí, ou seja, um quadro atrasado. As ações de onda ≥ 1
        saem com 1/60 s a menos, o que cancela o atraso exatamente.
        """
        if self.relatorio is None:
            raise RuntimeError("crie o ambiente com gravar=True para salvar relatórios")
        if self.relatorio.resultado == "playing" and self.sim.estado != "playing":
            self.relatorio.terminar(self.sim.estado, self.sim)
        if para_repetir and not getattr(self.relatorio, "_ajustado", False):
            self.relatorio._ajustado = True
            ondas = self.relatorio.ondas
            # d[n] = quanto o started_at registrado da onda n sai deslocado do instante real da chamada.
            # O recorded_player anota _started[n] UM quadro depois da chamada e calcula a chamada seguinte
            # (sobreposta: com a onda anterior ainda sem limpar) como _started[n-1] + started_at(n) - started_at(n-1);
            # para cair no quadro exato, started_at(n) - started_at(n-1) tem que ser o intervalo real menos 1/60.
            # Chamada com campo limpo usa started_at(n) direto (sem deslocamento). Cadeias de sobreposição
            # acumulam -1/60 por elo. As ações da onda n (tempo relativo a started_at(n)) compensam o deslocamento.
            desloc = {0: 0.0}
            for onda in ondas:
                n = int(onda["number"])
                anterior = ondas[n - 2] if n >= 2 else None
                sobreposta = anterior is not None and (
                    anterior["cleared_at"] is None or anterior["cleared_at"] > onda["started_at"])
                desloc[n] = desloc[n - 1] - PASSO if sobreposta else 0.0
            for acao in self.relatorio.acoes:
                if acao["wave"] >= 1:
                    acao["time"] += desloc[int(acao["wave"])] - PASSO
            for onda in ondas:
                onda["started_at"] += desloc[int(onda["number"])]
        caminho = self.relatorio.salvar(caminho)
        return caminho

    def historico_como_roteiro(self) -> list[list]:
        """O histórico de ações no formato de monstervale_ia/roteiro.py (quadro, ação, ...)."""
        roteiro = []
        for quadro, acao in self.historico:
            if acao == ACAO_CHAMAR:
                roteiro.append([quadro, "call"])
                continue
            if acao == ACAO_ESPERAR:  # esperar é só não fazer nada: o roteiro não precisa dela
                continue
            tipo, celula = divmod(acao, CELULAS)
            y, x = divmod(celula, COLUNAS)
            if tipo < len(CLASSES):
                roteiro.append([quadro, "place", CLASSES[tipo], x, y])
            else:
                roteiro.append([quadro, "upgrade" if tipo == TIPO_MELHORAR else "dismiss", x, y])
        return roteiro
