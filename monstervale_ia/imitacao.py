"""Imitação: aprender com as partidas humanas antes (ou durante) o PPO.

Ideia: o PPO sozinho estagna na Fase 2 (só guerreiros), mas os humanos vencem com magos melhorados
numa casa-chave. Em vez de esperar o acaso descobrir isso, copiamos o humano (clonagem de
comportamento): a rede aprende a prever a ação do humano em cada situação, com a mesma máscara de
ações do PPO, e depois o PPO refina.

Como transformar uma partida humana em demonstração
---------------------------------------------------
O jogo grava as ações com o campo ``wave`` = ondas já iniciadas quando a ação foi feita. O ambiente só
constrói com o tempo parado e avança chamando a onda, então a partida é REPETIDA no ambiente: antes de
chamar a onda ``w + 1``, fazem-se as ações com ``wave == w`` (na ordem do arquivo), pulando as que a
máscara proíbe (por exemplo, o humano gastou o ouro de outro jeito, ou passou do limite de ações por
construção). Só serve de demonstração a repetição que VENCE: a que perde ensinaria a perder.
Cada passo (observação, máscara, ação) vira um exemplo, inclusive os "chamar onda".
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from monstervale_ia.agentes import jogar
from monstervale_ia.ambiente import (
    ACAO_CHAMAR,
    ACAO_ESPERAR,
    CELULAS,
    CLASSES,
    TIPO_DISPENSAR,
    TIPO_MELHORAR,
    AmbienteMonstervale,
    indice_acao,
)
from monstervale_ia.ppo import escolher, perda_imitacao

RAIZ = Path(__file__).resolve().parent.parent
PASTA_PARTIDAS = RAIZ / "jogo" / "tests" / "fixtures" / "partidas"
SEMENTE_REPETICAO = 0


@dataclass
class Demonstracao:
    """Uma partida humana repetida no ambiente: um exemplo por passo."""

    arquivo: str
    grid: np.ndarray  # [n, C, A, L] float32
    globais: np.ndarray  # [n, G] float32
    mascaras: np.ndarray  # [n, N_ACOES] bool
    acoes: np.ndarray  # [n] int64
    recompensas: np.ndarray  # [n] float64, as do ambiente
    estado: str  # "won", "lost" ou "playing" (a repetição travou)
    estrelas: int
    vidas: int
    feitas: int  # ações humanas que a máscara permitiu (sem contar chamar onda)
    invalidas: int  # ações humanas que a máscara proibiu e foram puladas
    resultado_humano: str = ""
    estrelas_humano: int = 0
    vidas_humano: int = 0
    quadros: int = 0  # duração da partida em quadros de 1/60 s (só preenchido por demonstracao_da_rede)

    def __len__(self) -> int:
        return len(self.acoes)

    def retornos(self, gamma: float) -> np.ndarray:
        """Retorno descontado a partir de cada passo: G_t = r_t + γ·G_{t+1}."""
        g = np.zeros(len(self.recompensas))
        acumulado = 0.0
        for t in reversed(range(len(self.recompensas))):
            acumulado = self.recompensas[t] + gamma * acumulado
            g[t] = acumulado
        return g

    def resumo(self) -> dict:
        return {
            "arquivo": self.arquivo, "passos": len(self), "estado": self.estado, "estrelas": self.estrelas,
            "vidas": self.vidas, "feitas": self.feitas, "invalidas": self.invalidas,
            "humano": {"resultado": self.resultado_humano, "estrelas": self.estrelas_humano, "vidas": self.vidas_humano},
        }


def _acao_humana(registro: dict) -> int:
    x, y = registro["cell"]
    if registro["action"] == "place":
        return indice_acao(CLASSES.index(registro["unit"]), x, y)
    return indice_acao(TIPO_MELHORAR if registro["action"] == "upgrade" else TIPO_DISPENSAR, x, y)


def repetir_partida(fase: str, caminho: Path, semente: int = SEMENTE_REPETICAO) -> Demonstracao:
    """Repete no ambiente a partida humana do arquivo (ver o texto do módulo)."""
    dados = json.loads(Path(caminho).read_text(encoding="utf-8"))
    return repetir_dados(fase, dados, Path(caminho).name, semente)


def repetir_dados(fase: str, dados: dict, nome: str = "", semente: int = SEMENTE_REPETICAO) -> Demonstracao:
    """Como ``repetir_partida``, mas sobre o JSON já lido (``nome`` vai para ``Demonstracao.arquivo``)."""
    por_onda: dict[int, list[dict]] = {}
    for registro in dados["actions"]:
        if registro["action"] in ("place", "upgrade", "dismiss"):
            por_onda.setdefault(int(registro["wave"]), []).append(registro)

    env = AmbienteMonstervale(fase)
    env.reset(seed=semente)
    grids, globais, mascaras, acoes, recompensas = [], [], [], [], []
    feitas = invalidas = 0
    terminou = False

    def passo(acao: int) -> None:
        nonlocal terminou
        obs, mascara = env._observacao(), env.action_masks()
        grids.append(obs["grid"]), globais.append(obs["global"]), mascaras.append(mascara), acoes.append(acao)
        _, r, term, trunc, _ = env.step(acao)
        recompensas.append(r)
        terminou = term or trunc

    onda = 0
    while not terminou:
        for registro in por_onda.get(onda, []):
            acao = _acao_humana(registro)
            if env.action_masks()[acao]:
                passo(acao)
                feitas += 1
            else:
                invalidas += 1
        if not env.action_masks()[ACAO_CHAMAR]:
            break  # não dá para chamar: a repetição trava (não deve acontecer)
        passo(ACAO_CHAMAR)
        onda += 1

    return Demonstracao(
        arquivo=nome,
        grid=np.stack(grids), globais=np.stack(globais), mascaras=np.stack(mascaras),
        acoes=np.array(acoes, dtype=np.int64), recompensas=np.array(recompensas),
        estado=env.sim.estado, estrelas=env.sim.estrelas() if env.sim.estado == "won" else 0,
        vidas=env.sim.vidas, feitas=feitas, invalidas=invalidas,
        resultado_humano=dados.get("result", ""), estrelas_humano=int(dados.get("stars", 0)),
        vidas_humano=int(dados.get("lives_final", 0)),
    )


def repeticoes(fase: str, pasta: Path | str = PASTA_PARTIDAS) -> list[Demonstracao]:
    """Repete TODAS as partidas humanas da fase que terminaram (won/lost); ``closed``/``restarted`` ficam de fora."""
    saida = []
    for caminho in sorted(Path(pasta).glob(f"partida_*_{fase}.json")):
        resultado = json.loads(caminho.read_text(encoding="utf-8")).get("result")
        if resultado in ("won", "lost"):
            saida.append(repetir_partida(fase, caminho))
    return saida


def aceitas(reps: list[Demonstracao], estrelas_minimas: int = 3) -> list[Demonstracao]:
    """Só as repetições que venceram no ambiente com pelo menos ``estrelas_minimas`` estrelas."""
    return [d for d in reps if d.estado == "won" and d.estrelas >= estrelas_minimas]


def demonstracoes(fase: str, pasta: Path | str = PASTA_PARTIDAS, estrelas_minimas: int = 3) -> list[Demonstracao]:
    """Demonstrações da fase: as partidas humanas cuja repetição no ambiente venceu com ≥ estrelas_minimas."""
    return aceitas(repeticoes(fase, pasta), estrelas_minimas)


# --- Ajuste da partida humana (antecipar ações para a construção anterior) ---------------------------

ACOES_DE_CONSTRUCAO = ("place", "upgrade", "dismiss")


def antecipar(partida: dict, indices) -> dict:
    """Cópia da partida com ``wave`` das ações de índice ``indices`` diminuído em 1 (feitas na construção
    anterior). Só esses campos mudam; o original não é tocado. Só vale ação de construção com wave >= 1."""
    copia = json.loads(json.dumps(partida))
    for i in sorted(set(indices)):
        registro = copia["actions"][i]
        if registro["action"] not in ACOES_DE_CONSTRUCAO or int(registro["wave"]) < 1:
            raise ValueError(f"ação {i} não pode ser antecipada: {registro}")
        registro["wave"] = int(registro["wave"]) - 1
    return copia


def _resumo_repeticao(d: Demonstracao) -> dict:
    return {"estado": d.estado, "estrelas": d.estrelas, "vidas": d.vidas, "feitas": d.feitas, "invalidas": d.invalidas}


def _nota(d: Demonstracao) -> tuple:
    """Quanto maior, melhor: vencer, depois estrelas, depois vidas."""
    return (d.estado == "won", d.estrelas, d.vidas)


def ajustar(
    fase: str, partida: dict, largura: int = 4, max_antecipadas: int = 8, tempo_limite: float = 600.0,
    max_avaliacoes: int | None = None, paciencia: int = 2, vidas_maximas: int | None = None, semente: int = SEMENTE_REPETICAO,
    aviso=None,
) -> dict:
    """Busca em feixe do conjunto de ações a antecipar que maximiza (venceu, estrelas, vidas) da repetição.

    Candidatas: ações de construção feitas no meio de onda (``wave`` >= 1). Cada rodada soma UMA candidata
    a cada conjunto do feixe e fica com os ``largura`` melhores (empate: conjunto menor, depois índices
    menores: determinístico); o feixe avança um nível por rodada, mesmo sem melhorar, porque o ganho
    costuma exigir várias antecipações juntas. Para ao achar 3★ com ``vidas_maximas`` (padrão: as vidas finais do humano),
    depois de ``paciencia`` rodadas sem melhorar o melhor, ao esgotar ``tempo_limite`` (s) ou ``max_avaliacoes``. Devolve
    {"antecipadas", "repeticao", "avaliacoes", "segundos", "partida": JSON ajustado, com o campo "ajuste"}.
    """
    import time
    inicio = time.monotonic()
    if vidas_maximas is None:
        vidas_maximas = int(partida.get("lives_final", 0))
    candidatas = [i for i, r in enumerate(partida["actions"])
                  if r["action"] in ACOES_DE_CONSTRUCAO and int(r["wave"]) >= 1]
    cache: dict[tuple, Demonstracao] = {}

    def avaliar(conjunto: tuple) -> Demonstracao:
        if conjunto not in cache:
            cache[conjunto] = repetir_dados(fase, antecipar(partida, conjunto), "", semente)
        return cache[conjunto]

    def ordem(conjunto: tuple) -> tuple:  # chave de ordenação: melhor primeiro
        n = _nota(avaliar(conjunto))
        return (-n[0], -n[1], -n[2], len(conjunto), conjunto)

    def acabou() -> bool:
        return time.monotonic() - inicio >= tempo_limite or (max_avaliacoes is not None and len(cache) >= max_avaliacoes)

    def otimo(conjunto: tuple) -> bool:
        d = avaliar(conjunto)
        return d.estado == "won" and d.estrelas >= 3 and d.vidas >= vidas_maximas

    melhor: tuple = ()
    avaliar(melhor)
    feixe = [melhor]
    sem_melhora = 0
    while not otimo(melhor) and not acabou() and len(feixe[0]) < max_antecipadas and sem_melhora < paciencia:
        novos = set()
        for base in feixe:
            for c in candidatas:
                if c in base or acabou():
                    continue
                novo = tuple(sorted(base + (c,)))
                avaliar(novo)
                novos.add(novo)
        if not novos:
            break
        feixe = sorted(novos, key=ordem)[:largura]  # o feixe sempre avança um nível, mesmo sem melhorar
        if ordem(feixe[0]) < ordem(melhor):
            melhor, sem_melhora = feixe[0], 0
            if aviso:
                aviso(melhor, cache[melhor])
        else:
            sem_melhora += 1
    d = cache[melhor]
    resumo = _resumo_repeticao(d)
    ajustada = antecipar(partida, melhor)
    ajustada["ajuste"] = {"antecipadas": list(melhor), "original": "", "repeticao": resumo}
    return {"antecipadas": list(melhor), "repeticao": resumo, "avaliacoes": len(cache),
            "segundos": time.monotonic() - inicio, "partida": ajustada}


# --- Treino ---------------------------------------------------------------------------------


def empilhar(demos: list[Demonstracao], gamma: float, dispositivo: str | torch.device = "cpu"):
    """Junta as demonstrações em tensores (grid, globais, máscara, ação, retorno descontado)."""
    return (
        torch.as_tensor(np.concatenate([d.grid for d in demos]), dtype=torch.float32, device=dispositivo),
        torch.as_tensor(np.concatenate([d.globais for d in demos]), dtype=torch.float32, device=dispositivo),
        torch.as_tensor(np.concatenate([d.mascaras for d in demos]), device=dispositivo),
        torch.as_tensor(np.concatenate([d.acoes for d in demos]), device=dispositivo),
        torch.as_tensor(np.concatenate([d.retornos(gamma) for d in demos]), dtype=torch.float32, device=dispositivo),
    )


def treinar_imitacao(
    rede, demos: list[Demonstracao], epocas: int = 300, taxa: float = 1e-3, coef_valor: float = 0.0,
    gamma: float = 0.999, semente: int = 1, dispositivo: str = "cpu", tamanho_minilote: int = 64,
    parar_em_acuracia: float | None = None,
) -> list[dict]:
    """Clonagem de comportamento: entropia cruzada da ação humana sobre os logits MASCARADOS.

    É a mesma distribuição do PPO (``rede.distribuicao``): a rede só divide probabilidade entre as ações
    permitidas. Com ``coef_valor`` > 0, a cabeça de valor também aprende o retorno descontado da
    demonstração. Determinístico dada a semente (CPU). Com ``parar_em_acuracia``, para na primeira época
    cuja acurácia chega nesse valor. A acurácia de cada época é medida DEPOIS dela, com os pesos finais
    (modo eval, sobre todas as demonstrações), não durante os passos do otimizador. Devolve [{"epoca", "perda", "acuracia"}, ...].
    """
    if not demos:
        raise ValueError("sem demonstrações para imitar")
    disp = torch.device(dispositivo)
    rede.to(disp).train()
    grid, glob, mascara, acao, retorno = empilhar(demos, gamma, disp)
    gerador = torch.Generator().manual_seed(semente)
    otimizador = torch.optim.Adam(rede.parameters(), lr=taxa, eps=1e-5)
    n = acao.shape[0]
    historico = []
    for epoca in range(1, epocas + 1):
        ordem = torch.randperm(n, generator=gerador).to(disp)
        perdas = []
        for inicio in range(0, n, tamanho_minilote):
            ml = ordem[inicio:inicio + tamanho_minilote]
            perda, _ = perda_imitacao(rede, grid[ml], glob[ml], mascara[ml], acao[ml])
            if coef_valor > 0:
                _, valor = rede(grid[ml], glob[ml])
                perda = perda + coef_valor * 0.5 * ((valor - retorno[ml]) ** 2).mean()
            otimizador.zero_grad()
            perda.backward()
            otimizador.step()
            perdas.append(perda.item() * len(ml))
        rede.eval()
        with torch.no_grad():
            acerto = perda_imitacao(rede, grid, glob, mascara, acao)[1].item()
        rede.train()
        historico.append({"epoca": epoca, "perda": sum(perdas) / n, "acuracia": acerto})
        if parar_em_acuracia is not None and acerto >= parar_em_acuracia:
            break
    rede.eval()
    return historico


@torch.no_grad()
def acuracia(rede, demos: list[Demonstracao], dispositivo: str | torch.device = "cpu") -> float:
    """Fração dos passos das demonstrações em que a ação mais provável (mascarada) é a do humano."""
    grid, glob, mascara, acao, _ = empilhar(demos, 0.0, dispositivo)
    return perda_imitacao(rede, grid, glob, mascara, acao)[1].item()


# --- Demonstrações no PPO (perda auxiliar) -------------------------------------------------------


def salvar_demos(demos: list[Demonstracao], caminho: Path | str) -> None:
    torch.save({"demos": demos}, caminho)


def carregar_demos(caminho: Path | str) -> list[Demonstracao]:
    return torch.load(caminho, map_location="cpu", weights_only=False)["demos"]


def tensores_das_demos(origem: str | dict, gamma: float, dispositivo):
    """Tensores para a perda auxiliar do PPO. ``origem``: caminho de um arquivo de salvar_demos, ou
    {"fase": ..., "estrelas_minimas": K} (repete as partidas humanas agora)."""
    if isinstance(origem, dict):
        demos = demonstracoes(origem["fase"], origem.get("pasta", PASTA_PARTIDAS), int(origem.get("estrelas_minimas", 3)))
    else:
        demos = carregar_demos(origem)
    if not demos:
        raise ValueError(f"nenhuma demonstração utilizável em {origem}")
    return empilhar(demos, gamma, dispositivo)[:4]


# --- Jogar com a rede ---------------------------------------------------------------------------


def demonstracao_da_rede(rede, fase: str, arquivo: str = "") -> Demonstracao:
    """Joga a gulosa da rede (semente 0) e grava cada passo como uma Demonstracao (a rede vira o "humano").

    Serve para o treino de uma rede mais rápida imitar a melhor rede de antes: ``resultado_humano`` e
    ``estrelas_humano`` repetem os da própria partida.
    """
    rede.eval()
    env = AmbienteMonstervale(fase, decidir_no_surgimento=rede.acoes_globais == 2)  # modo da rede (C2)
    env.reset(seed=SEMENTE_REPETICAO)
    rng = np.random.default_rng(SEMENTE_REPETICAO)
    grids, globais, mascaras, acoes, recompensas = [], [], [], [], []
    terminou = False
    while not terminou:
        obs, mascara = env._observacao(), env.action_masks()
        acao = escolher(rede, obs, mascara, True, rng)
        grids.append(obs["grid"]), globais.append(obs["global"]), mascaras.append(mascara), acoes.append(acao)
        _, r, term, trunc, _ = env.step(acao)
        recompensas.append(r)
        terminou = term or trunc
    estrelas = env.sim.estrelas() if env.sim.estado == "won" else 0
    return Demonstracao(
        arquivo=arquivo,
        grid=np.stack(grids), globais=np.stack(globais), mascaras=np.stack(mascaras),
        acoes=np.array(acoes, dtype=np.int64), recompensas=np.array(recompensas),
        estado=env.sim.estado, estrelas=estrelas, vidas=env.sim.vidas,
        feitas=sum(1 for a in acoes if a not in (ACAO_CHAMAR, ACAO_ESPERAR)), invalidas=0,
        resultado_humano=env.sim.estado, estrelas_humano=estrelas, vidas_humano=env.sim.vidas,
        quadros=env.quadro,
    )


def demonstracao_com_esperar(rede_antiga, fase: str, arquivo: str = "") -> Demonstracao:
    """Demonstração no modo "decidir no surgimento" que repete a partida gulosa da rede ANTIGA.

    Joga a gulosa da rede antiga no modo antigo (``rede_antiga.acoes_globais == 1``), guarda as ações
    e as repete em ``AmbienteMonstervale(fase, decidir_no_surgimento=True)``, inserindo ``ACAO_ESPERAR``
    sempre que o ambiente estiver parado no meio da onda antes da próxima ação registrada. Grava
    observação, máscara, ação e recompensa do modo novo e confere que estado, vidas e quadros finais são
    IGUAIS aos da partida antiga: assim a rede expandida pode aprender a jogar igual à antiga.
    """
    antiga = demonstracao_da_rede(rede_antiga, fase, arquivo=arquivo)
    env = AmbienteMonstervale(fase, decidir_no_surgimento=True)
    env.reset(seed=SEMENTE_REPETICAO)
    grids, globais, mascaras, acoes, recompensas = [], [], [], [], []
    meio_de_onda, terminou = False, False

    def passo(acao: int) -> None:
        nonlocal meio_de_onda, terminou
        obs, mascara = env._observacao(), env.action_masks()
        if not mascara[acao]:
            raise AssertionError(f"ação {acao} proibida pela máscara do modo novo (meio_de_onda={meio_de_onda})")
        grids.append(obs["grid"]), globais.append(obs["global"]), mascaras.append(mascara), acoes.append(acao)
        _, r, term, trunc, info = env.step(acao)
        recompensas.append(r)
        meio_de_onda = bool(info.get("meio_de_onda", False))
        terminou = term or trunc

    for acao in antiga.acoes:
        while meio_de_onda and not terminou:
            passo(ACAO_ESPERAR)
        if terminou:
            break
        passo(int(acao))
    while not terminou:  # sobrou onda para acabar depois da última ação registrada
        passo(ACAO_ESPERAR)
    estrelas = env.sim.estrelas() if env.sim.estado == "won" else 0
    if (env.sim.estado, env.sim.vidas, env.quadro) != (antiga.estado, antiga.vidas, antiga.quadros):
        raise AssertionError(
            f"a repetição no modo novo divergiu: {(env.sim.estado, env.sim.vidas, env.quadro)} "
            f"≠ {(antiga.estado, antiga.vidas, antiga.quadros)} (estado, vidas, quadros)"
        )
    return Demonstracao(
        arquivo=arquivo,
        grid=np.stack(grids), globais=np.stack(globais), mascaras=np.stack(mascaras),
        acoes=np.array(acoes, dtype=np.int64), recompensas=np.array(recompensas),
        estado=env.sim.estado, estrelas=estrelas, vidas=env.sim.vidas,
        feitas=sum(1 for a in acoes if a not in (ACAO_CHAMAR, ACAO_ESPERAR)), invalidas=0,
        resultado_humano=antiga.estado, estrelas_humano=antiga.estrelas, vidas_humano=antiga.vidas,
        quadros=env.quadro,
    )


def jogar_gulosa(rede, fase: str) -> dict:
    """Uma partida gulosa (determinística) da rede: resultado e ações por tipo."""
    rede.eval()
    env = AmbienteMonstervale(fase, decidir_no_surgimento=rede.acoes_globais == 2)  # modo da rede (C2)

    def agir(e: AmbienteMonstervale, rng: np.random.Generator) -> int:
        return escolher(rede, e._observacao(), e.action_masks(), True, rng)

    r = jogar(env, agir, SEMENTE_REPETICAO)
    contagem = {"melhorar": 0, "dispensar": 0, "chamar_onda": 0}
    for _, acao in env.historico:
        if acao == ACAO_CHAMAR:
            contagem["chamar_onda"] += 1
        elif acao == ACAO_ESPERAR:
            continue
        elif acao // CELULAS == TIPO_MELHORAR:
            contagem["melhorar"] += 1
        elif acao // CELULAS == TIPO_DISPENSAR:
            contagem["dispensar"] += 1
    return {
        "estado": r["estado"], "estrelas": r["estrelas"], "vidas": r["vidas"], "onda": r["onda"],
        "retorno": r["retorno"],
        "posicionou": {c.removeprefix("colocou_"): v for c, v in r.items() if c.startswith("colocou_")},
        **contagem,
    }
