"""Plano de partida da etapa D: formato, validação e mutações (tudo puro, sem efeito colateral).

Um plano é o mesmo JSON das partidas humanas e dos relatórios: ``actions`` (``wave``, ``time``, ``action``,
``unit``, ``cell``...) e ``waves`` (``started_at``, ``cleared_at``). Para mutar, ele é decomposto em:

- ``acoes``: lista de dicts ``{onda, rel, acao, unit, cell, level}``, ordenada por (onda, rel). ``onda`` é o
  número de ondas já chamadas quando a ação acontece (0 = antes da 1ª chamada) e ``rel`` é o instante em
  segundos desde a chamada da onda ``onda`` (sempre 0 na onda 0);
- ``atrasos``: lista indexada pelo número da onda (índice 0 e 1 sempre ``None``). ``atrasos[n]`` é o instante
  da chamada da onda n, em segundos desde a chamada da n-1, quando ela é feita com a onda anterior ainda em
  campo. ``None`` = "no campo limpo" (chama assim que a onda anterior acaba).

Invariantes que toda mutação mantém (conferidas por ``_normalizar``): colocar só em célula construível e livre
naquele ponto da sequência, de uma classe liberada na fase; melhorar só em célula ocupada com nível < 3;
dispensar só em célula ocupada; ciclar a prioridade só em célula ocupada (cada ação ``priority`` é UM clique do
``cycle_priority`` do jogo: first → last → strongest → closest → first). Se a mutação sorteada não cabe, ela devolve o plano igual (nunca um inválido).
A repetição (``busca.repetir_plano``) ainda pode deixar ações pendentes (ouro, limite por construção); isso é
normal e não quebra nada.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from monstervale_ia.ambiente import CLASSES
from monstervale_ia.dados_jogo import carregar_fase
from monstervale_ia.humano import NIVEL_MAXIMO
from monstervale_ia.mapa import Mapa

ACOES = ("place", "upgrade", "dismiss", "priority")
INFINITO = 1000.0  # "duração" de onda usada ao montar o JSON de um plano (ver ``compor``)
FIM_DA_ONDA = 1.0e3  # ``rel`` de uma ação "no fim da onda anterior" (vira campo limpo na repetição)
ATRASO_MAXIMO = 900.0


@dataclass(frozen=True)
class Contexto:
    """O que as mutações precisam saber da fase."""

    fase: str
    construiveis: tuple[tuple[int, int], ...]
    classes: tuple[str, ...]  # classes liberadas na fase
    total_ondas: int

    @classmethod
    def de_fase(cls, fase: str) -> "Contexto":
        dados = carregar_fase(fase)
        mapa = Mapa.carregar(fase)
        return cls(
            fase=fase,
            construiveis=tuple(sorted(mapa.construiveis)),
            classes=tuple(c for c in CLASSES if c in dados["classes"]),
            total_ondas=len(dados["waves"]),
        )


# --- Decomposição e montagem -----------------------------------------------------------------------------


def decompor(plano: dict, ctx: Contexto) -> tuple[list[dict], list[float | None]]:
    """JSON do plano → (acoes, atrasos). Ignora registros que não são de construção."""
    ondas = plano.get("waves", [])
    acoes = []
    for r in plano["actions"]:
        if r["action"] not in ACOES:
            continue
        onda = int(r["wave"])
        rel = 0.0 if onda == 0 else float(r["time"]) - float(ondas[onda - 1]["started_at"])
        acoes.append({
            "onda": onda, "rel": max(rel, 0.0), "acao": r["action"], "unit": r["unit"],
            "cell": (int(r["cell"][0]), int(r["cell"][1])), "level": int(r.get("level", 1)),
        })
    atrasos: list[float | None] = [None] * (ctx.total_ondas + 1)
    # Campo limpo = nenhuma onda anterior ainda em campo (o MAIOR cleared_at das ondas 1..n-1; None = infinito):
    # com ondas sobrepostas a n-1 pode terminar antes de uma mais antiga.
    limpeza = 0.0
    for n in range(2, min(len(ondas), ctx.total_ondas) + 1):
        c = ondas[n - 2]["cleared_at"]
        limpeza = float("inf") if c is None or limpeza == float("inf") else max(limpeza, float(c))
        inicio, inicio_anterior = float(ondas[n - 1]["started_at"]), float(ondas[n - 2]["started_at"])
        if inicio < limpeza:
            atrasos[n] = max(inicio - inicio_anterior, 0.0)
    return _ordenar(acoes), atrasos


def _ordenar(acoes: list[dict]) -> list[dict]:
    return sorted(acoes, key=lambda a: (a["onda"], a["rel"]))  # estável: a ordem do arquivo desempata


def _normalizar(acoes: list[dict], ctx: Contexto) -> list[dict] | None:
    """Confere a ocupação na ordem da sequência e preenche ``unit`` e ``level``. ``None`` se inválida."""
    ocupacao: dict[tuple[int, int], list] = {}  # célula -> [classe, nível]
    construiveis = set(ctx.construiveis)
    saida = []
    for a in _ordenar(acoes):
        a = dict(a)
        celula = a["cell"]
        if a["acao"] == "place":
            if celula not in construiveis or celula in ocupacao or a["unit"] not in ctx.classes:
                return None
            ocupacao[celula] = [a["unit"], 1]
        else:
            if celula not in ocupacao:
                return None
            ocupante = ocupacao[celula]
            if a["acao"] == "upgrade":
                if ocupante[1] >= NIVEL_MAXIMO:
                    return None
                ocupante[1] += 1
            elif a["acao"] == "dismiss":
                del ocupacao[celula]
            # "priority": só precisa da célula ocupada; o nível não muda
            a["unit"] = ocupante[0]
        a["level"] = ocupacao[celula][1] if celula in ocupacao else a["level"]
        saida.append(a)
    return saida


def compor(fase: str, acoes: list[dict], atrasos: list[float | None], ctx: Contexto) -> dict:
    """(acoes, atrasos) → JSON do plano. Os tempos das ondas são sintéticos (só as diferenças importam)."""
    inicios = [0.0] * (ctx.total_ondas + 2)  # indexado pelo número da onda; [0] não é usado
    for n in range(2, ctx.total_ondas + 1):
        atraso = atrasos[n]
        inicios[n] = inicios[n - 1] + (min(atraso, ATRASO_MAXIMO) if atraso is not None else INFINITO)
    # campo limpo: a onda n acaba exatamente quando a n+1 é chamada (sem sobreposição); com atraso, ela
    # acaba muito depois (sobreposição)
    fins = [0.0] + [
        inicios[n + 1] if n < ctx.total_ondas and atrasos[n + 1] is None else inicios[n] + INFINITO
        for n in range(1, ctx.total_ondas + 1)
    ]
    ondas = [
        {"number": n, "started_at": inicios[n], "cleared_at": fins[n]} for n in range(1, ctx.total_ondas + 1)
    ]
    registros = []
    for a in _ordenar(acoes):
        tempo = 0.0 if a["onda"] == 0 else inicios[a["onda"]] + a["rel"]
        registros.append({
            "time": tempo, "action": a["acao"], "unit": a["unit"], "cell": [a["cell"][0], a["cell"][1]],
            "level": a["level"], "gold_after": 0, "wave": a["onda"],
        })
    return {"level": fase, "actions": registros, "waves": ondas}


def validar_plano(plano: dict, ctx: Contexto) -> list[str]:
    """Lista de problemas do plano (vazia se o formato e as invariantes estão ok)."""
    erros: list[str] = []
    for chave in ("actions", "waves"):
        if not isinstance(plano.get(chave), list):
            return [f"falta a lista '{chave}'"]
    ondas = plano["waves"]
    construiveis = set(ctx.construiveis)
    for r in plano["actions"]:
        for campo in ("wave", "time", "action", "unit", "cell"):
            if campo not in r:
                return [f"ação sem '{campo}': {r}"]
        if r["action"] not in ACOES:
            erros.append(f"ação desconhecida: {r['action']}")
        if r["unit"] not in CLASSES:
            erros.append(f"classe desconhecida: {r['unit']}")
        if len(r["cell"]) != 2 or tuple(r["cell"]) not in construiveis:
            erros.append(f"célula não construível: {r['cell']}")
        if not (isinstance(r["wave"], int) and 0 <= r["wave"] <= ctx.total_ondas):
            erros.append(f"onda fora de 0..{ctx.total_ondas}: {r['wave']}")
        elif r["wave"] >= 1 and (r["wave"] > len(ondas) or float(r["time"]) < float(ondas[r["wave"] - 1]["started_at"]) - 1e-6):
            erros.append(f"ação antes do início da onda {r['wave']}: {r['time']}")
    for n, onda in enumerate(ondas, 1):
        if onda.get("number") != n or "started_at" not in onda or "cleared_at" not in onda:
            erros.append(f"onda {n} mal formada")
    if len(ondas) > ctx.total_ondas:
        erros.append("ondas demais")
    if erros:
        return erros
    try:
        acoes, _ = decompor(plano, ctx)
    except (KeyError, IndexError, ValueError, TypeError) as erro:
        return [f"não decompõe: {erro!r}"]
    ordem = [(a["onda"], a["rel"]) for a in acoes]
    if ordem != sorted(ordem):
        erros.append("ações fora de ordem")
    if _normalizar(acoes, ctx) is None:
        erros.append("ocupação inválida (colocar em célula ocupada, melhorar/dispensar em célula vazia, nível > 3...)")
    return erros


# --- Mutações --------------------------------------------------------------------------------------------
# Cada uma recebe (acoes, atrasos, rng, ctx), que já são cópias, e devolve (acoes, atrasos) ou None (não coube).

DELTAS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 15.0)


def _vizinhas(celula: tuple[int, int], ctx: Contexto, raio: int = 2) -> list[tuple[int, int]]:
    return [c for c in ctx.construiveis if c != celula and max(abs(c[0] - celula[0]), abs(c[1] - celula[1])) <= raio]


def _cadeia(acoes: list[dict], i: int) -> list[int]:
    """Índices das ações do mesmo ocupante que a de índice i (um colocar): ela, os melhorar e o dispensar."""
    celula, indices = acoes[i]["cell"], [i]
    for j in range(i + 1, len(acoes)):
        if acoes[j]["cell"] == celula:
            if acoes[j]["acao"] == "place":
                break
            indices.append(j)
            if acoes[j]["acao"] == "dismiss":
                break
    return indices


def _escolher(rng, itens):
    return itens[int(rng.integers(len(itens)))]


def _mover_instante(acoes, atrasos, rng, ctx):
    if not acoes:
        return None
    a = acoes[int(rng.integers(len(acoes)))]
    delta = _escolher(rng, DELTAS) * (1.0 if rng.random() < 0.5 else -1.0)
    onda, rel = a["onda"], a["rel"] + delta
    if onda == 0:
        if delta <= 0:
            return None
        onda, rel = 1, delta  # da fase de construção inicial para o começo da onda 1
    elif rel < 0:
        onda, rel = onda - 1, FIM_DA_ONDA if onda > 1 else 0.0  # fim da onda anterior = campo limpo antes da chamada
    elif onda < ctx.total_ondas and rng.random() < 0.1:
        onda, rel = onda + 1, 0.0  # início da onda seguinte
    a["onda"], a["rel"] = onda, (0.0 if onda == 0 else rel)
    return acoes, atrasos


def _trocar_celula(acoes, atrasos, rng, ctx):
    colocar = [i for i, a in enumerate(acoes) if a["acao"] == "place"]
    if not colocar:
        return None
    i = _escolher(rng, colocar)
    antiga = acoes[i]["cell"]
    vizinhas = _vizinhas(antiga, ctx)
    nova = _escolher(rng, vizinhas) if vizinhas and rng.random() < 0.7 else _escolher(rng, ctx.construiveis)
    if nova == antiga:
        return None
    for j in _cadeia(acoes, i):
        acoes[j]["cell"] = nova
    return acoes, atrasos


def _trocar_classe(acoes, atrasos, rng, ctx):
    colocar = [i for i, a in enumerate(acoes) if a["acao"] == "place"]
    if not colocar or len(ctx.classes) < 2:
        return None
    i = _escolher(rng, colocar)
    nova = _escolher(rng, [c for c in ctx.classes if c != acoes[i]["unit"]])
    for j in _cadeia(acoes, i):
        acoes[j]["unit"] = nova
    return acoes, atrasos


def _inserir(acoes, atrasos, rng, ctx):
    onda = int(rng.integers(0, ctx.total_ondas + 1))
    rel = 0.0 if onda == 0 else float(rng.uniform(0.0, 30.0))
    novo = {"onda": onda, "rel": rel, "unit": "", "cell": (0, 0), "level": 1}
    ocupadas = _ocupacao_antes(acoes, onda, rel)
    if rng.random() < 0.55 or not ocupadas:
        livres = [c for c in ctx.construiveis if c not in ocupadas]
        if not livres:
            return None
        novo.update(acao="place", unit=_escolher(rng, ctx.classes), cell=_escolher(rng, livres))
    else:
        celula = _escolher(rng, sorted(ocupadas))
        novo.update(acao="upgrade" if rng.random() < 0.85 else "dismiss", cell=celula, unit=ocupadas[celula][0])
    return acoes + [novo], atrasos


def _ocupacao_antes(acoes: list[dict], onda: int, rel: float) -> dict:
    ocupacao: dict[tuple[int, int], list] = {}
    for a in _ordenar(acoes):
        if (a["onda"], a["rel"]) > (onda, rel):
            break
        if a["acao"] == "place":
            ocupacao[a["cell"]] = [a["unit"], 1]
        elif a["cell"] in ocupacao:
            if a["acao"] == "upgrade":
                ocupacao[a["cell"]][1] += 1
            elif a["acao"] == "dismiss":
                del ocupacao[a["cell"]]
    return ocupacao


def _remover(acoes, atrasos, rng, ctx):
    if not acoes:
        return None
    i = int(rng.integers(len(acoes)))
    sair = set(_cadeia(acoes, i)) if acoes[i]["acao"] == "place" else {i}
    return [a for j, a in enumerate(acoes) if j not in sair], atrasos


def _mover_chamada(acoes, atrasos, rng, ctx):
    if ctx.total_ondas < 2:
        return None
    n = int(rng.integers(2, ctx.total_ondas + 1))
    atual = atrasos[n]
    if atual is None:
        atrasos[n] = float(rng.uniform(2.0, 30.0))  # passa a chamar no meio da onda anterior
    elif rng.random() < 0.25:
        atrasos[n] = None  # volta a chamar só com o campo limpo
    else:
        atrasos[n] = min(max(atual + _escolher(rng, DELTAS) * (1.0 if rng.random() < 0.5 else -1.0), 0.5), ATRASO_MAXIMO)
    return acoes, atrasos


def _trocar_ordem(acoes, atrasos, rng, ctx):
    if len(acoes) < 2:
        return None
    i = int(rng.integers(len(acoes) - 1))
    j = i + 1 if rng.random() < 0.7 else int(rng.integers(len(acoes)))
    if i == j:
        return None
    for campo in ("acao", "unit", "cell"):
        acoes[i][campo], acoes[j][campo] = acoes[j][campo], acoes[i][campo]
    return acoes, atrasos


def _grupo_de_cliques(acoes: list[dict], i: int) -> set[int]:
    """Índices dos cliques de prioridade do mesmo ciclo que o de índice i (mesma célula, mesmo instante)."""
    a = acoes[i]
    return {j for j, b in enumerate(acoes) if b["acao"] == "priority" and b["cell"] == a["cell"]
            and b["onda"] == a["onda"] and abs(b["rel"] - a["rel"]) < 1e-9}


def _trocar_prioridade(acoes, atrasos, rng, ctx):
    """Insere um ciclo de 1 a 3 cliques de prioridade numa unidade existente naquele instante, ou remove um ciclo."""
    cliques = [i for i, a in enumerate(acoes) if a["acao"] == "priority"]
    if cliques and rng.random() < 0.3:
        sair = _grupo_de_cliques(acoes, _escolher(rng, cliques))
        return [a for j, a in enumerate(acoes) if j not in sair], atrasos
    onda = int(rng.integers(0, ctx.total_ondas + 1))
    rel = 0.0 if onda == 0 else float(rng.uniform(0.0, 30.0))
    ocupadas = _ocupacao_antes(acoes, onda, rel)
    if not ocupadas:
        return None
    celula = _escolher(rng, sorted(ocupadas))
    novos = [{"onda": onda, "rel": rel, "acao": "priority", "unit": ocupadas[celula][0], "cell": celula,
              "level": ocupadas[celula][1]} for _ in range(int(rng.integers(1, 4)))]
    return acoes + novos, atrasos


MUTACOES: dict[str, Callable] = {
    "mover_instante": _mover_instante,
    "trocar_celula": _trocar_celula,
    "trocar_classe": _trocar_classe,
    "inserir": _inserir,
    "remover": _remover,
    "mover_chamada": _mover_chamada,
    "trocar_ordem": _trocar_ordem,
    "trocar_prioridade": _trocar_prioridade,
}
PESOS = {
    "mover_instante": 25, "trocar_celula": 15, "trocar_classe": 8, "inserir": 12, "remover": 8,
    "mover_chamada": 22, "trocar_ordem": 5,
    "trocar_prioridade": 8,
}
MUTACAO_DE_PRIORIDADE = "trocar_prioridade"  # fica fora do sorteio com ``prioridade=False`` (a busca sem ela)


def mutar(plano: dict, rng: np.random.Generator, ctx: Contexto, nome: str | None = None,
          tentativas: int = 8, prioridade: bool = True) -> dict:
    """Devolve um plano novo com UMA mutação (``nome`` ou sorteada pelo peso). Nunca mexe no ``plano`` recebido.

    Se a mutação não cabe (resultaria em plano inválido), tenta de novo até ``tentativas`` vezes e, no fim,
    devolve uma cópia do plano original. Com ``prioridade=False`` a mutação de prioridade não entra no sorteio
    (o sorteio fica idêntico ao de antes dela existir).
    """
    acoes, atrasos = decompor(plano, ctx)
    nomes = [n for n in PESOS if prioridade or n != MUTACAO_DE_PRIORIDADE]
    pesos = np.array([PESOS[n] for n in nomes], dtype=float)
    for _ in range(tentativas):
        escolhido = nome or nomes[int(rng.choice(len(nomes), p=pesos / pesos.sum()))]
        resultado = MUTACOES[escolhido](copy.deepcopy(acoes), list(atrasos), rng, ctx)
        if resultado is None:
            continue
        novas = _normalizar(resultado[0], ctx)
        if novas is not None:
            return compor(plano.get("level", ctx.fase), novas, resultado[1], ctx)
    return compor(plano.get("level", ctx.fase), acoes, atrasos, ctx)
