"""Etapa D: formato do plano e mutações (sem efeito colateral, sempre válidas)."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from monstervale_ia.plano import (
    MUTACOES,
    Contexto,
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
