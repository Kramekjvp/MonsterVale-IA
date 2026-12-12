"""Exploração forçada: bloqueio de uma classe em parte das partidas (Fase 2)."""

import functools
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from monstervale_ia import mini_td as mt
from monstervale_ia.ambiente import CLASSES, TIPO_DISPENSAR, TIPO_MELHORAR, AmbienteMonstervale, indice_acao
from monstervale_ia.ppo import ConfigPPO, selecionar_para_janela, treinar

RAIZ = Path(__file__).resolve().parent.parent
G = CLASSES.index("warrior")
A = CLASSES.index("archer")
M = CLASSES.index("mage")
OFFSET_LIBERADAS = 3 + 10  # ouro, vidas, ondas + MONSTROS


def _liberadas(obs):
    return obs["global"][OFFSET_LIBERADAS:OFFSET_LIBERADAS + len(CLASSES)]


def _tem_posicionar(env, k):
    m = env.action_masks()
    return any(m[indice_acao(k, x, y)] for x, y in env.mapa.construiveis)


def _env(**kw):
    return AmbienteMonstervale("level_02", **kw)


# --- Ambiente --------------------------------------------------------------------------


def test_bloqueio_total_esconde_o_guerreiro():
    env = _env(bloqueio=("warrior",), fracao_bloqueio=1.0)
    for semente in range(4):
        obs, info = env.reset(seed=semente)
        assert info["bloqueio"] == 1.0
        assert not _tem_posicionar(env, G)
        assert _tem_posicionar(env, A) and _tem_posicionar(env, M)
        assert _liberadas(obs)[G] == 0.0 and _liberadas(obs)[A] == 1.0
        obs2, *_ = env.step(indice_acao(A, *env.mapa.celulas_junto_a_estrada()[0]))
        assert _liberadas(obs2)[G] == 0.0 and not _tem_posicionar(env, G)


def test_fracao_parcial_mistura_e_e_deterministica():
    def sequencia(semente):
        env = _env(bloqueio=("warrior",), fracao_bloqueio=0.5)
        saida = []
        env.reset(seed=semente)
        for _ in range(40):
            obs, info = env.reset()
            saida.append(info["bloqueio"])
            assert (_liberadas(obs)[G] == 0.0) == (info["bloqueio"] == 1.0)
            assert _tem_posicionar(env, G) == (info["bloqueio"] == 0.0)
        return saida

    a = sequencia(7)
    assert 0.0 in a and 1.0 in a
    assert a == sequencia(7)
    assert a != sequencia(8)


def test_padrao_nao_muda_nada_nem_consome_o_np_random():
    puro, novo = _env(), _env(bloqueio=("warrior",), fracao_bloqueio=0.0)
    o1, i1 = puro.reset(seed=3)
    o2, i2 = novo.reset(seed=3)
    estado = novo.np_random.bit_generator.state
    novo.reset()
    assert novo.np_random.bit_generator.state == estado
    novo.reset(seed=3)
    np.testing.assert_array_equal(o1["grid"], o2["grid"])
    np.testing.assert_array_equal(o1["global"], o2["global"])
    np.testing.assert_array_equal(puro.action_masks(), novo.action_masks())
    assert i2["bloqueio"] == 0.0
    assert set(i1) <= set(i2)
    assert _liberadas(o1)[G] == 1.0


def test_bloqueio_sem_lista_nao_faz_nada():
    env = _env(fracao_bloqueio=1.0)
    _, info = env.reset(seed=0)
    assert info["bloqueio"] == 0.0 and _tem_posicionar(env, G)


def test_classe_invalida_e_classe_nao_liberada():
    with pytest.raises(ValueError):
        _env(bloqueio=("dragao",), fracao_bloqueio=1.0)
    # spearman não está liberada na level_02: ignorada no sorteio
    env = _env(bloqueio=("spearman",), fracao_bloqueio=1.0)
    _, info = env.reset(seed=0)
    assert info["bloqueio"] == 0.0 and _tem_posicionar(env, G)


def test_sorteio_uniforme_entre_as_classes_liberadas():
    env = _env(bloqueio=("warrior", "mage", "spearman"), fracao_bloqueio=1.0)
    env.reset(seed=1)
    vistos = set()
    for _ in range(40):
        obs, _ = env.reset()
        zeradas = [k for k in (A, G, M) if _liberadas(obs)[k] == 0.0]
        assert len(zeradas) == 1
        vistos.add(zeradas[0])
    assert vistos == {G, M}


def test_colocou_conta_so_posicionamentos():
    env = _env()
    _, info = env.reset(seed=0)
    assert {k: v for k, v in info.items() if k.startswith("colocou_")} == {
        "colocou_archer": 0, "colocou_warrior": 0, "colocou_mage": 0}
    cel = env.mapa.celulas_junto_a_estrada()
    env.step(indice_acao(A, *cel[0]))
    _, _, _, _, info = env.step(indice_acao(G, *cel[1]))
    assert (info["colocou_archer"], info["colocou_warrior"], info["colocou_mage"]) == (1, 1, 0)
    _, _, _, _, info = env.step(indice_acao(TIPO_DISPENSAR, *cel[1]))
    assert (info["colocou_archer"], info["colocou_warrior"]) == (1, 1)
    # melhorar não conta como posicionar
    if env.action_masks()[indice_acao(TIPO_MELHORAR, *cel[0])]:
        _, _, _, _, info = env.step(indice_acao(TIPO_MELHORAR, *cel[0]))
        assert (info["colocou_archer"], info["colocou_warrior"]) == (1, 1)
    _, info = env.reset()
    assert info["colocou_archer"] == 0


# --- Janela ----------------------------------------------------------------------------


def test_janela_ignora_partidas_com_bloqueio():
    partidas = [{"estrelas": 3.0, "bloqueio": 1.0}, {"estrelas": 1.0, "bloqueio": 0.0}, {"estrelas": 0.0}]
    assert selecionar_para_janela(partidas) == partidas[1:]
    assert selecionar_para_janela([]) == []


# --- Treino ----------------------------------------------------------------------------


def _config(pasta, **kw):
    base = dict(total_passos=3 * 2 * 8, n_ambientes=2, passos_por_coleta=8, epocas=1, minilotes=2,
                pasta=str(pasta), janela_partidas=1, dispositivo="cpu", rede=dict(largura=8, camadas=1, oculta=8))
    base.update(kw)
    return ConfigPPO(**base)


@pytest.mark.parametrize("assincrono", [False, True])
def test_treino_curto_com_bloqueio_registra_metricas(tmp_path, assincrono):
    fabrica = functools.partial(AmbienteMonstervale, "level_02", bloqueio=("warrior",), fracao_bloqueio=0.5)
    _, historico = treinar(fabrica, 9, _config(tmp_path, assincrono=assincrono, total_passos=40 * 2 * 8))
    com_partidas = [h for h in historico if "partida/bloqueio" in h]
    assert com_partidas
    assert all(0.0 <= h["partida/bloqueio"] <= 1.0 for h in com_partidas)
    assert any("partida/colocou_archer" in h for h in com_partidas)
    livres = [h for h in historico if "livre/colocou_warrior" in h]
    assert livres, "com fração 0,5 alguma atualização tem partida livre"
    assert all("livre/colocou_mage" in h for h in livres)


@pytest.mark.parametrize("assincrono", [False, True])
def test_livre_so_conta_partidas_sem_bloqueio(tmp_path, assincrono):
    fabrica = functools.partial(AmbienteMonstervale, "level_02", bloqueio=("warrior",), fracao_bloqueio=1.0)
    _, historico = treinar(fabrica, 9, _config(tmp_path, assincrono=assincrono, total_passos=40 * 2 * 8))
    com_partidas = [h for h in historico if "partida/bloqueio" in h]
    assert com_partidas and all(h["partida/bloqueio"] == 1.0 for h in com_partidas)
    assert all("livre/colocou_warrior" not in h for h in historico)
    assert all("janela/vitorias" not in h for h in historico)  # nenhuma partida livre entra na janela
    assert all(h.get("partida/colocou_warrior", 0.0) == 0.0 for h in com_partidas)


def test_csv_e_gravado_a_cada_atualizacao(tmp_path):
    vistos = []

    def avaliacao(rede, passo):
        linhas = (tmp_path / "metricas.csv").read_text(encoding="utf-8").splitlines()
        vistos.append(len(linhas))
        return {}

    config = _config(tmp_path, total_passos=3 * 2 * 8, avaliar_a_cada=1)
    treinar(mt.MiniTD, mt.TIPOS_POR_CELULA, config, avaliacao=avaliacao)
    # a avaliação da atualização 2 já enxerga as linhas da atualização 1 (cabeçalho + dados)
    assert vistos[1] > 5 and vistos[2] > vistos[1]


def test_sem_bloqueio_dois_treinos_dao_os_mesmos_pesos(tmp_path):
    a, _ = treinar(mt.MiniTD, mt.TIPOS_POR_CELULA, _config(tmp_path / "a", total_passos=2 * 2 * 8))
    b, _ = treinar(mt.MiniTD, mt.TIPOS_POR_CELULA, _config(tmp_path / "b", total_passos=2 * 2 * 8))
    for p, q in zip(a.parameters(), b.parameters()):
        assert torch.equal(p, q)


# --- Script treinar_fase -------------------------------------------------------------------


def _carregar_script():
    spec = importlib.util.spec_from_file_location("treinar_fase_teste", RAIZ / "ferramentas" / "treinar_fase.py")
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


def test_ambiente_json_e_retomar_preservam_o_bloqueio(tmp_path, monkeypatch):
    import monstervale_ia.ppo as ppo
    script = _carregar_script()
    monkeypatch.setattr(script, "RAIZ", tmp_path)
    capturado = []

    def falso_treinar(fabrica, tipos, config, avaliacao=None, retomar=False):
        capturado.append((fabrica, avaliacao, retomar))
        return None, []

    monkeypatch.setattr(ppo, "treinar", falso_treinar)
    monkeypatch.setattr(sys, "argv", ["x", "--fase", "level_02", "--nome", "t", "--bloquear", "warrior",
                                      "--bloquear", "mage", "--fracao-bloqueio", "0.25", "--passos", "10"])
    script.principal()
    pasta = tmp_path / "resultados" / "treinos" / "t"
    assert json.loads((pasta / "ambiente.json").read_text(encoding="utf-8")) == {
        "fase": "level_02", "bloqueio": ["warrior", "mage"], "fracao_bloqueio": 0.25}
    assert (pasta / "fase.txt").read_text(encoding="utf-8").strip() == "level_02"
    fab = capturado[0][0]
    assert fab.args == ("level_02",)
    assert fab.keywords == {"bloqueio": ("warrior", "mage"), "fracao_bloqueio": 0.25}

    (pasta / "config.json").write_text(json.dumps({"total_passos": 10}), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["x", "--nome", "t", "--retomar"])
    script.principal()
    assert capturado[-1][2] is True
    fab = capturado[-1][0]
    assert fab.args == ("level_02",)
    assert fab.keywords == {"bloqueio": ("warrior", "mage"), "fracao_bloqueio": 0.25}

    # treino antigo: só fase.txt, sem bloqueio
    (pasta / "ambiente.json").unlink()
    script.principal()
    fab = capturado[-1][0]
    assert fab.args == ("level_02",)
    assert fab.keywords == {"bloqueio": (), "fracao_bloqueio": 0.0}


def test_avaliar_gulosa_devolve_colocou_por_classe():
    from monstervale_ia.rede import RedePolitica
    script = _carregar_script()
    rede = RedePolitica(12, 29, 9, largura=8, camadas=1, oculta=8)
    r = script.avaliar_gulosa(rede, 0, "level_02")
    assert {"colocou_archer", "colocou_warrior", "colocou_mage", "venceu"} <= set(r)


def test_help_com_saida_em_pipe_nao_quebra():
    r = subprocess.run([sys.executable, str(RAIZ / "ferramentas" / "treinar_fase.py"), "--help"],
                       cwd=RAIZ, capture_output=True, text=True, encoding="utf-8",
                       env={**os.environ, "PYTHONIOENCODING": "cp1252"})
    assert r.returncode == 0, r.stderr
    assert "--bloquear" in r.stdout
