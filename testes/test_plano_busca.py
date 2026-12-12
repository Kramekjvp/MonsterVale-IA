"""Etapa D: formato do plano e mutações (sem efeito colateral, sempre válidas)."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from monstervale_ia.plano import (
    MUTACOES,
    Contexto,
    _normalizar,
    _ocupacao_antes,
    compor,
    decompor,
    mutar,
    validar_plano,
)

RAIZ = Path(__file__).resolve().parent.parent
GULOSA = RAIZ / "resultados" / "c2" / "level_01_partida_gulosa.json"
FASE = "level_01"


@pytest.fixture(scope="module")
def ctx():
    return Contexto.de_fase(FASE)


@pytest.fixture(scope="module")
def semente_plano():
    return json.loads(GULOSA.read_text(encoding="utf-8"))


def test_semente_gulosa_e_valida(semente_plano, ctx):
    assert validar_plano(semente_plano, ctx) == []


def test_decompor_e_compor_preservam_as_acoes(semente_plano, ctx):
    acoes, atrasos = decompor(semente_plano, ctx)
    plano = compor(FASE, acoes, atrasos, ctx)
    assert validar_plano(plano, ctx) == []
    acoes2, atrasos2 = decompor(plano, ctx)
    assert [(a["onda"], a["acao"], a["unit"], a["cell"]) for a in acoes2] == [
        (a["onda"], a["acao"], a["unit"], a["cell"]) for a in acoes]
    assert atrasos2 == pytest.approx(atrasos) if None not in atrasos else atrasos2 == atrasos
    for a, b in zip(acoes, acoes2):
        assert b["rel"] == pytest.approx(a["rel"], abs=1e-9)


@pytest.mark.parametrize("nome", sorted(MUTACOES))
def test_cada_mutacao_gera_plano_valido_e_nao_altera_o_original(nome, semente_plano, ctx):
    original = copy.deepcopy(semente_plano)
    rng = np.random.default_rng(1)
    plano = compor(FASE, *decompor(semente_plano, ctx), ctx)
    congelado = copy.deepcopy(plano)
    mudou = 0
    for _ in range(150):
        novo = mutar(plano, rng, ctx, nome=nome)
        assert validar_plano(novo, ctx) == []
        assert plano == congelado  # sem efeito colateral
        mudou += novo != plano
        plano = novo if rng.random() < 0.5 else plano
        congelado = copy.deepcopy(plano)
    assert semente_plano == original
    assert mudou > 0, f"a mutação {nome} nunca mudou nada"


def test_mutacao_aleatoria_encadeada_continua_valida(semente_plano, ctx):
    rng = np.random.default_rng(7)
    plano = compor(FASE, *decompor(semente_plano, ctx), ctx)
    for _ in range(400):
        plano = mutar(plano, rng, ctx)
        assert validar_plano(plano, ctx) == []


def test_validar_pega_ocupacao_invalida(semente_plano, ctx):
    plano = compor(FASE, *decompor(semente_plano, ctx), ctx)
    ruim = copy.deepcopy(plano)
    ruim["actions"].insert(0, {"time": 0.0, "action": "dismiss", "unit": "archer", "cell": [0, 0],
                               "level": 1, "gold_after": 0, "wave": 0})
    assert validar_plano(ruim, ctx)
    ruim = copy.deepcopy(plano)
    ruim["actions"][0]["unit"] = "dragao"
    assert validar_plano(ruim, ctx)


# --- Prioridade de ataque ----------------------------------------------------------------------------------


def _cliques(plano):
    return [a for a in plano["actions"] if a["action"] == "priority"]


def test_mutacao_de_prioridade_so_mexe_em_cliques_e_so_em_unidade_existente(semente_plano, ctx):
    rng = np.random.default_rng(2)
    plano = compor(FASE, *decompor(semente_plano, ctx), ctx)
    assert not _cliques(plano)
    for _ in range(60):
        antes = len(_cliques(plano))
        novo = mutar(plano, rng, ctx, nome="trocar_prioridade")
        assert validar_plano(novo, ctx) == []
        # só mexe em prioridade: as outras ações ficam como estavam
        assert len(novo["actions"]) - len(_cliques(novo)) == len(plano["actions"]) - antes
        plano = novo
    assert _cliques(plano)
    acoes, _ = decompor(plano, ctx)
    assert _normalizar(acoes, ctx) is not None  # todo clique cai numa célula ocupada


def test_mutacao_de_prioridade_insere_de_1_a_3_cliques_e_remove_ciclos(semente_plano, ctx):
    rng = np.random.default_rng(3)
    plano = compor(FASE, *decompor(semente_plano, ctx), ctx)
    saltos = set()
    for _ in range(300):
        novo = mutar(plano, rng, ctx, nome="trocar_prioridade")
        saltos.add(len(_cliques(novo)) - len(_cliques(plano)))
        plano = novo
    assert {1, 2, 3} <= saltos  # insere ciclos de 1 a 3 cliques
    assert any(s < 0 for s in saltos)  # e remove ciclos


def test_prioridade_em_celula_vazia_e_invalida(semente_plano, ctx):
    plano = compor(FASE, *decompor(semente_plano, ctx), ctx)
    ruim = copy.deepcopy(plano)
    ruim["actions"].insert(0, {"time": 0.0, "action": "priority", "unit": "archer", "cell": list(ctx.construiveis[0]),
                               "level": 1, "gold_after": 0, "wave": 0})
    assert validar_plano(ruim, ctx)


def test_sem_prioridade_o_sorteio_nunca_gera_clique(semente_plano, ctx):
    rng = np.random.default_rng(11)
    plano = compor(FASE, *decompor(semente_plano, ctx), ctx)
    for _ in range(300):
        plano = mutar(plano, rng, ctx, prioridade=False)
        assert validar_plano(plano, ctx) == []
    assert not _cliques(plano)
    rng = np.random.default_rng(11)
    plano = compor(FASE, *decompor(semente_plano, ctx), ctx)
    for _ in range(300):
        plano = mutar(plano, rng, ctx)
    assert _cliques(plano)  # ligada por padrão


def test_prioridade_nao_conta_como_dispensa_na_ocupacao(semente_plano, ctx):
    rng = np.random.default_rng(5)
    plano = compor(FASE, *decompor(semente_plano, ctx), ctx)
    for _ in range(40):
        plano = mutar(plano, rng, ctx, nome="trocar_prioridade")
    acoes, _ = decompor(plano, ctx)
    sem_clique = [a for a in acoes if a["acao"] != "priority"]
    assert _ocupacao_antes(acoes, 99, 0.0) == _ocupacao_antes(sem_clique, 99, 0.0)
