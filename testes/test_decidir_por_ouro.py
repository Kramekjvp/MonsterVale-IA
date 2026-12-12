"""Etapa C3: o ambiente também para no meio da onda quando o ouro passa a pagar uma ação (decidir_por_ouro)."""

import numpy as np
import pytest

from monstervale_ia.agentes import heuristico
from monstervale_ia.ambiente import (
    ACAO_CHAMAR,
    ACAO_ESPERAR,
    CLASSES,
    TIPO_MELHORAR,
    AmbienteMonstervale,
    indice_acao,
)

FASE = "level_01"


def _env(**opcoes) -> AmbienteMonstervale:
    opcoes.setdefault("decidir_por_ouro", True)
    env = AmbienteMonstervale(FASE, decidir_no_surgimento=True, **opcoes)
    env.reset(seed=0)
    return env


def _politica(env, rng) -> int:
    """Heurístico que constrói sempre que a máscara deixa, mas nunca sobrepõe ondas: no meio da onda espera."""
    if not hasattr(env, "_agente_teste"):
        env._agente_teste = heuristico(None)
    acao = env._agente_teste(env, rng)
    return ACAO_ESPERAR if acao == ACAO_CHAMAR and env._meio_de_onda else acao


def _jogar(env, rng_semente=0, limite=3000):
    rng = np.random.default_rng(rng_semente)
    eventos = []  # (onda, quadro, paradas_ouro, pode_chamar) a cada parada no meio da onda
    for _ in range(limite):
        _, _, term, trunc, info = env.step(_politica(env, rng))
        if info["meio_de_onda"]:
            eventos.append((info["onda"], info["quadro"], info.get("paradas_ouro", 0), env.sim.pode_chamar_onda()))
        if term or trunc:
            break
    return eventos


def test_exige_decidir_no_surgimento():
    with pytest.raises(ValueError):
        AmbienteMonstervale(FASE, decidir_por_ouro=True)


def test_desligado_e_identico_ao_c2():
    def historico(**opcoes):
        env = AmbienteMonstervale(FASE, decidir_no_surgimento=True, **opcoes)
        env.reset(seed=0)
        _jogar(env)
        return env.historico, env.quadro, env.sim.vidas, env.sim.ouro

    assert historico() == historico(decidir_por_ouro=False, max_pontos_ouro=1, intervalo_min_ouro=1)
    assert "paradas_ouro" not in AmbienteMonstervale(FASE, decidir_no_surgimento=True).reset()[1]


def test_para_por_ouro_no_meio_do_surgimento():
    env = _env(intervalo_min_ouro=1)
    eventos = _jogar(env)
    # alguma parada por ouro com a onda ainda surgindo (pode_chamar falso): só a C3 faz isso
    assert any(not pode for _, _, _, pode in eventos)
    assert env.sim.estado != "playing" or env.quadro > 0


def test_limite_de_paradas_por_onda():
    for maximo in (0, 1, 2):
        env = _env(max_pontos_ouro=maximo, intervalo_min_ouro=1)
        por_onda: dict[int, int] = {}
        for onda, _, paradas, pode in _jogar(env):
            por_onda[onda] = max(por_onda.get(onda, 0), paradas)
        assert all(v <= maximo for v in por_onda.values())
        if maximo == 0:
            assert not any(not pode for _, _, _, pode in _jogar(_env(max_pontos_ouro=0, intervalo_min_ouro=1)))


def test_intervalo_minimo_entre_paradas():
    intervalo = 300
    env = _env(intervalo_min_ouro=intervalo)
    rng = np.random.default_rng(0)
    ultimo = None
    for _ in range(3000):
        antes = env.quadro
        acao = _politica(env, rng)
        _, _, term, trunc, info = env.step(acao)
        if acao in (ACAO_CHAMAR, ACAO_ESPERAR) and info["meio_de_onda"] and not env.sim.pode_chamar_onda():
            # parada por ouro durante o surgimento
            assert info["quadro"] - antes >= intervalo
            ultimo = info["quadro"]
        if term or trunc:
            break
    assert ultimo is not None


def test_acoes_permitidas_funcionam_e_esperar_segue():
    env = _env(intervalo_min_ouro=1)
    rng = np.random.default_rng(3)
    for _ in range(3000):
        mascara = env.action_masks()
        assert mascara.any()
        _, _, term, trunc, info = env.step(_politica(env, rng))  # o assert da construção confere cada ação
        if term or trunc:
            break
    assert env.sim.estado in ("won", "lost")


def test_parada_so_quando_a_mascara_cresce():
    """Em cada parada por ouro durante o surgimento há mais ações de construção que no ponto anterior."""
    env = _env(intervalo_min_ouro=1)
    rng = np.random.default_rng(1)
    construcao = lambda m: int(m[:ACAO_CHAMAR].sum())
    antes = None
    for _ in range(3000):
        acao = _politica(env, rng)
        if acao in (ACAO_CHAMAR, ACAO_ESPERAR):
            antes = construcao(env.action_masks())
        _, _, term, trunc, info = env.step(acao)
        if antes is not None and info["meio_de_onda"] and not env.sim.pode_chamar_onda():
            assert construcao(env.action_masks()) > antes
        antes = None
        if term or trunc:
            break


def test_relatorio_com_acoes_no_meio_da_onda(tmp_path):
    env = _env(gravar=True, intervalo_min_ouro=1)
    rng = np.random.default_rng(0)
    no_meio = 0
    for _ in range(3000):
        acao = _politica(env, rng)
        if env._meio_de_onda and acao not in (ACAO_CHAMAR, ACAO_ESPERAR):
            no_meio += 1  # construção com monstros em campo
        _, _, term, trunc, _ = env.step(acao)
        if term or trunc:
            break
    assert no_meio >= 3
    # ação registrada com monstros em campo: o tempo dela cai depois do início da onda e antes de limpar
    ondas = env.relatorio.ondas
    durante = [
        a for a in env.relatorio.acoes
        if a["wave"] >= 1 and ondas[a["wave"] - 1]["started_at"] < a["time"]
        and (ondas[a["wave"] - 1]["cleared_at"] is None or a["time"] < ondas[a["wave"] - 1]["cleared_at"])
    ]
    assert len(durante) >= no_meio
    env.salvar_relatorio(tmp_path / "p.json")
    assert (tmp_path / "p.json").exists()


def test_ganho_ouro_parada_gera_mais_pontos_e_respeita_limites():
    base = _jogar(_env(intervalo_min_ouro=30))
    env = _env(intervalo_min_ouro=30, ganho_ouro_parada=1, max_pontos_ouro=3)
    denso = _jogar(env)
    assert all(p <= 3 for _, _, p, _ in denso)
    com = _jogar(_env(intervalo_min_ouro=30, ganho_ouro_parada=1, max_pontos_ouro=200))
    assert sum(1 for e in com if not e[3]) > sum(1 for e in base if not e[3])


def test_ganho_zero_e_identico():
    def h(**o):
        env = _env(**o)
        _jogar(env)
        return env.historico

    assert h() == h(ganho_ouro_parada=0)
    with pytest.raises(ValueError):
        AmbienteMonstervale(FASE, decidir_no_surgimento=True, decidir_por_ouro=True, ganho_ouro_parada=-1)
