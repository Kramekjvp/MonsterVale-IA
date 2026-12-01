"""Etapa C2: o ambiente decide também no fim do surgimento da onda (decidir_no_surgimento)."""

import json

import numpy as np
import pytest

from monstervale_ia.agentes import heuristico
from monstervale_ia.ambiente import (
    ACAO_CHAMAR,
    ACAO_ESPERAR,
    CLASSES,
    N_ACOES,
    N_GLOBAL,
    AmbienteMonstervale,
    Recompensas,
    indice_acao,
)

FASE = "level_01"


def _ligado(**opcoes) -> AmbienteMonstervale:
    env = AmbienteMonstervale(FASE, decidir_no_surgimento=True, **opcoes)
    env.reset(seed=0)
    return env


def _chamar_ate_o_meio(env, maximo=5):
    """Chama ondas até parar no meio de uma onda (devolve True se parou)."""
    for _ in range(maximo):
        _, _, terminou, truncou, info = env.step(ACAO_CHAMAR)
        if info["meio_de_onda"]:
            return True
        if terminou or truncou:
            return False
    return False


def test_constantes():
    assert ACAO_ESPERAR == N_ACOES == 1981


def test_desligado_e_identico_ao_de_antes():
    env = AmbienteMonstervale(FASE)
    obs, info = env.reset(seed=0)
    assert env.action_space.n == 1981
    assert env.action_masks().shape == (1981,)
    assert obs["global"].shape == (N_GLOBAL,)
    assert info["meio_de_onda"] is False
    assert not env.decidir_no_surgimento
    # uma onda completa: nunca para no meio
    _, _, _, _, info = env.step(ACAO_CHAMAR)
    assert info["meio_de_onda"] is False
    assert env.sim.campo_limpo() or env.sim.estado != "playing"


def test_desligado_recompensas_conhecidas():
    """Partida do heurístico com e sem a opção desligada explícita: mesmas recompensas e quadros."""

    def jogar(**opcoes):
        env = AmbienteMonstervale(FASE, **opcoes)
        env.reset(seed=0)
        rng = np.random.default_rng(0)
        agente = heuristico(None)
        rs = []
        while True:
            _, r, t, tr, _ = env.step(agente(env, rng))
            rs.append(r)
            if t or tr:
                return rs, env.quadro

    assert jogar() == jogar(decidir_no_surgimento=False)


def test_ligado_espacos():
    env = _ligado()
    assert env.action_space.n == N_ACOES + 1
    assert env.action_masks().shape == (N_ACOES + 1,)
    obs, _ = env.reset(seed=0)
    assert obs["global"].shape == (N_GLOBAL + 3,)
    assert env.observation_space["global"].shape == (N_GLOBAL + 3,)
    assert env.observation_space["global"].contains(obs["global"])
    # no começo (construção com campo limpo) esperar é proibido
    assert not env.action_masks()[ACAO_ESPERAR]
    assert env.action_masks()[ACAO_CHAMAR]
    np.testing.assert_array_equal(obs["global"][N_GLOBAL:], [0.0, 0.0, 0.0])


def test_para_no_meio_da_onda_com_monstros_vivos():
    env = _ligado()
    assert _chamar_ate_o_meio(env, maximo=1)
    sim = env.sim
    assert sim.monstros and sim.pode_chamar_onda() and not sim.campo_limpo()
    mascara = env.action_masks()
    assert mascara[ACAO_ESPERAR] and mascara[ACAO_CHAMAR]
    g = env._observacao()["global"]
    assert g[N_GLOBAL] == pytest.approx(len(sim.monstros) / 50.0)
    assert 0.0 <= g[N_GLOBAL + 1] <= 1.0
    assert g[N_GLOBAL + 2] == 1.0
    maior = max(m.distancia / m.comprimento_rota() for m in sim.monstros)
    assert g[N_GLOBAL + 1] == pytest.approx(maior, abs=1e-6)


def test_construir_no_meio_da_onda_nao_passa_tempo_e_respeita_limite():
    env = _ligado(max_acoes_por_construcao=2)
    assert _chamar_ate_o_meio(env, 1)
    quadro = env.quadro
    mascara = env.action_masks()
    colocar = np.flatnonzero(mascara[: len(CLASSES) * 220])
    assert len(colocar) > 0
    _, r, _, _, info = env.step(int(colocar[0]))
    assert r == 0.0 and env.quadro == quadro and info["meio_de_onda"]
    mascara = env.action_masks()
    colocar = np.flatnonzero(mascara[: len(CLASSES) * 220])
    if len(colocar):
        env.step(int(colocar[0]))
    else:  # sem ouro para outra classe: dispensa o que colocou
        env.step(int(np.flatnonzero(mascara)[0]))
    mascara = env.action_masks()
    assert set(np.flatnonzero(mascara)) == {ACAO_CHAMAR, ACAO_ESPERAR}


def test_esperar_leva_a_construcao_com_campo_limpo():
    env = _ligado()
    assert _chamar_ate_o_meio(env, 1)
    _, _, terminou, truncou, info = env.step(ACAO_ESPERAR)
    assert not (terminou or truncou)
    assert info["meio_de_onda"] is False
    assert env.sim.campo_limpo()
    assert not env.action_masks()[ACAO_ESPERAR]
    assert env.action_masks()[ACAO_CHAMAR]
    assert env._observacao()["global"][N_GLOBAL + 2] == 0.0


def test_esperar_fora_do_meio_e_recusado():
    env = _ligado()
    with pytest.raises(ValueError):
        env.step(ACAO_ESPERAR)


def test_chamar_no_meio_sobrepoe_ondas_e_paga_bonus():
    env = _ligado()
    assert _chamar_ate_o_meio(env, 1)
    sim = env.sim
    ouro = sim.ouro
    bonus = sim.bonus_chamada_antecipada()
    assert bonus > 0
    _, _, _, _, info = env.step(ACAO_CHAMAR)
    assert sim.ondas_iniciadas() == 2
    assert sim.ouro >= ouro + bonus  # o bônus entrou (abates só somam)
    assert len(sim._ondas_ativas) >= 2 or not info["meio_de_onda"]


def test_bonus_antecipado_entra_no_ouro_exato():
    env = _ligado()
    assert _chamar_ate_o_meio(env, 1)
    sim = env.sim
    ouro = sim.ouro
    bonus = sim.bonus_chamada_antecipada()
    # só o chamar_onda, antes de rodar quadros: o bônus entra de uma vez
    copia = env._copiar(sim)
    assert copia.chamar_onda()
    assert copia.ouro == ouro + bonus
    assert len(copia._ondas_ativas) == 2


def test_ultima_onda_nao_gera_ponto_do_meio():
    env = _ligado()
    total = env.sim.total_ondas()
    env.sim.invencivel = True  # só para a partida chegar ao fim sem derrota
    agente = np.random.default_rng(0)
    for _ in range(10 * total):
        mascara = env.action_masks()
        if env.sim.ondas_iniciadas() == total:
            # última onda já chamada: nunca há ponto do meio
            assert not mascara[ACAO_ESPERAR] and not env._meio_de_onda
        acao = ACAO_ESPERAR if mascara[ACAO_ESPERAR] else ACAO_CHAMAR
        _, _, terminou, truncou, info = env.step(acao)
        if env.sim.ondas_iniciadas() == total and env.sim.estado == "playing":
            assert not info["meio_de_onda"]
        if terminou or truncou:
            break
    assert env.sim.estado == "won"
    assert agente is not None


def test_sempre_esperar_equivale_ao_modo_desligado():
    def jogar(ligado: bool):
        env = AmbienteMonstervale(
            FASE, decidir_no_surgimento=ligado,
            recompensas=Recompensas(tempo=0.1, tempo_referencia=600.0, perfeita=0.25),
        )
        env.reset(seed=0)
        rng = np.random.default_rng(3)
        agente = heuristico(None)
        total = 0.0
        while True:
            acao = agente(env, rng)
            _, r, t, tr, info = env.step(acao)
            total += r
            while not (t or tr) and info["meio_de_onda"]:
                _, r, t, tr, info = env.step(ACAO_ESPERAR)
                total += r
            if t or tr:
                return info["vidas"], info["ouro"], info["quadro"], info["estado"], total

    off = jogar(False)
    on = jogar(True)
    assert on[:4] == off[:4]
    assert on[4] == pytest.approx(off[4])


def test_acoes_sorteadas_pela_mascara_nao_quebram():
    env = _ligado(max_acoes_por_construcao=4)
    rng = np.random.default_rng(1)
    passos_meio = 0
    for _ in range(3000):
        mascara = env.action_masks()
        assert mascara.shape == (N_ACOES + 1,) and mascara.any()
        # favorece chamar/esperar para a partida andar
        if (mascara[ACAO_CHAMAR] or mascara[ACAO_ESPERAR]) and rng.random() < 0.5:
            validas = [a for a in (ACAO_CHAMAR, ACAO_ESPERAR) if mascara[a]]
            acao = int(rng.choice(validas))
        else:
            acao = int(rng.choice(np.flatnonzero(mascara)))
        _, _, terminou, truncou, info = env.step(acao)
        passos_meio += info["meio_de_onda"]
        if terminou or truncou:
            break
    assert passos_meio > 0
    assert env.sim.estado in ("won", "lost", "playing")


def test_instantaneos_so_na_construcao_com_campo_limpo():
    env = AmbienteMonstervale(FASE, decidir_no_surgimento=True, inicio_tardio=0.5, onda_inicio_tardio=1)
    env.reset(seed=0)
    _chamar_ate_o_meio(env, 1)
    assert env._instantaneos == []
    env.step(ACAO_ESPERAR)
    assert len(env._instantaneos) == 1
    assert env._instantaneos[0][0].campo_limpo()


def test_relatorio_com_acoes_do_meio_da_onda(tmp_path):
    env = AmbienteMonstervale(FASE, decidir_no_surgimento=True, gravar=True)
    env.reset(seed=0)
    assert _chamar_ate_o_meio(env, 1)
    mascara = env.action_masks()
    colocar = np.flatnonzero(mascara[: len(CLASSES) * 220])
    env.step(int(colocar[0]))
    tempo_sim = env.sim.tempo
    env.step(ACAO_ESPERAR)
    env.step(ACAO_CHAMAR)
    caminho = env.salvar_relatorio(tmp_path / "meio.json", para_repetir=False)
    dados = json.loads(caminho.read_text(encoding="utf-8"))
    acao = dados["actions"][0]
    assert acao["action"] == "place" and acao["wave"] == 1
    assert acao["time"] == pytest.approx(tempo_sim)
    assert acao["time"] > 0  # tempo real, depois de a onda 1 começar
    assert len(dados["waves"]) == 2
    # o roteiro ignora "esperar"
    assert [a[1] for a in env.historico_como_roteiro()] == ["call", "place", "call"]
