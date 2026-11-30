"""Recompensa de tempo e bônus de partida perfeita (etapa C1, decisão 7 revista)."""

import pickle
from functools import partial

import numpy as np
import pytest

from monstervale_ia.agentes import heuristico
from monstervale_ia.ambiente import ACAO_CHAMAR, AmbienteMonstervale, Recompensas

PASSO = 1.0 / 60.0


def _jogar(recompensas: Recompensas, fase: str = "level_01", classes=None, **opcoes):
    """Joga a partida do heurístico. Devolve (lista de recompensas, ambiente final)."""
    env = AmbienteMonstervale(fase, recompensas=recompensas, **opcoes)
    env.reset(seed=0)
    rng = np.random.default_rng(0)
    agente = heuristico(classes)
    lista = []
    while True:
        _, r, terminou, truncou, _ = env.step(agente(env, rng))
        lista.append(r)
        if terminou or truncou:
            return lista, env


def test_padroes_desligam_as_parcelas_novas():
    r = Recompensas()
    assert (r.tempo, r.tempo_referencia, r.perfeita) == (0.0, 0.0, 0.0)


def test_padroes_nao_mudam_as_recompensas():
    base, _ = _jogar(Recompensas())
    explicito, _ = _jogar(Recompensas(tempo=0.0, tempo_referencia=0.0, perfeita=0.0))
    assert base == explicito
    # tempo > 0 sem referência (ou o contrário) também fica desligado
    assert _jogar(Recompensas(tempo=0.1, tempo_referencia=0.0))[0] == base
    assert _jogar(Recompensas(tempo=0.0, tempo_referencia=100.0))[0] == base


def test_tempo_soma_menos_o_peso_na_partida_inteira():
    base, env = _jogar(Recompensas())
    duracao = env.quadro * PASSO
    com_tempo, _ = _jogar(Recompensas(tempo=0.1, tempo_referencia=duracao))
    assert sum(com_tempo) - sum(base) == pytest.approx(-0.1)


def test_tempo_e_proporcional_aos_segundos_de_cada_onda():
    env = AmbienteMonstervale("level_01", recompensas=Recompensas(tempo=0.2, tempo_referencia=50.0))
    env.reset()
    quadro = env.quadro
    _, r, *_ = env.step(ACAO_CHAMAR)
    segundos = (env.quadro - quadro) / 60.0
    assert segundos > 0
    # nenhuma vida perdida na primeira onda sem defesa? Compara com o ambiente sem tempo.
    sem = AmbienteMonstervale("level_01")
    sem.reset()
    _, r0, *_ = sem.step(ACAO_CHAMAR)
    assert r - r0 == pytest.approx(-0.2 * segundos / 50.0)


def test_tempo_vale_em_derrota():
    def perder(recompensas):
        env = AmbienteMonstervale("level_01", recompensas=recompensas)
        env.reset()
        total = 0.0
        while True:
            _, r, t, tr, _ = env.step(ACAO_CHAMAR)
            total += r
            if t or tr:
                assert env.sim.estado == "lost"
                return total, env.quadro * PASSO

    sem, duracao = perder(Recompensas())
    com, _ = perder(Recompensas(tempo=0.1, tempo_referencia=duracao))
    assert com - sem == pytest.approx(-0.1)


def test_perfeita_aparece_na_vitoria_com_vidas_cheias():
    # level_01 só com guerreiros vence sem perder nenhuma das 20 vidas.
    base, env = _jogar(Recompensas(), classes=["warrior"])
    assert env.sim.estado == "won" and env.sim.vidas == env.sim.vidas_iniciais()
    perf, _ = _jogar(Recompensas(perfeita=0.7), classes=["warrior"])
    assert sum(perf) - sum(base) == pytest.approx(0.7)
    assert perf[:-1] == base[:-1]  # o bônus entra só na última onda


def test_perfeita_nao_aparece_na_vitoria_com_vidas_perdidas():
    # level_01 só com arqueiros vence, mas termina com 12 vidas.
    base, env = _jogar(Recompensas(), classes=["archer"])
    assert env.sim.estado == "won" and env.sim.vidas < env.sim.vidas_iniciais()
    perf, _ = _jogar(Recompensas(perfeita=0.7), classes=["archer"])
    assert perf == base


def test_perfeita_nao_aparece_na_derrota():
    def perder(recompensas):
        env = AmbienteMonstervale("level_01", recompensas=recompensas)
        env.reset()
        total = 0.0
        while True:
            _, r, t, tr, _ = env.step(ACAO_CHAMAR)
            total += r
            if t or tr:
                assert env.sim.estado == "lost"
                return total

    assert perder(Recompensas(perfeita=5.0)) == perder(Recompensas())


def test_recompensas_serializavel_por_pickle():
    r = Recompensas(tempo=0.1, tempo_referencia=120.0, perfeita=0.05)
    assert pickle.loads(pickle.dumps(r)) == r
    fabrica = partial(AmbienteMonstervale, "level_01", recompensas=r)
    env = pickle.loads(pickle.dumps(fabrica))()
    assert env.recompensas == r
