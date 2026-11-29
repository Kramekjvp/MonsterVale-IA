"""Ajuste das partidas humanas: antecipar ações para a construção anterior (level_05) e as flags --pasta-partidas."""

import importlib.util
import json
import sys
from dataclasses import asdict
from pathlib import Path

import pytest

from monstervale_ia import imitacao as im

RAIZ = Path(__file__).resolve().parent.parent
NOME_L5 = "partida_2026-11-07_12-12-05_level_05.json"
CAMINHO_L5 = im.PASTA_PARTIDAS / NOME_L5


def _ferramenta(nome: str):
    caminho = RAIZ / "ferramentas" / f"{nome}.py"
    spec = importlib.util.spec_from_file_location(f"ferramenta_{nome}", caminho)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


@pytest.fixture(scope="module")
def partida():
    return json.loads(CAMINHO_L5.read_text(encoding="utf-8"))


def test_antecipar_muda_so_os_campos_certos(partida):
    original = json.loads(json.dumps(partida))
    nova = im.antecipar(partida, [9, 10, 11])
    assert partida == original  # não toca no original
    for i, (a, b) in enumerate(zip(partida["actions"], nova["actions"])):
        if i in (9, 10, 11):
            assert b["wave"] == a["wave"] - 1
            assert {k: v for k, v in b.items() if k != "wave"} == {k: v for k, v in a.items() if k != "wave"}
        else:
            assert a == b
    assert {k: v for k, v in nova.items() if k != "actions"} == {k: v for k, v in partida.items() if k != "actions"}


def test_antecipar_recusa_acao_na_construcao_inicial(partida):
    with pytest.raises(ValueError):
        im.antecipar(partida, [0])  # wave 0: já é a primeira construção


@pytest.mark.lento
def test_conjunto_9_10_11_da_level_05_da_2_estrelas_e_17_vidas(partida):
    d = im.repetir_dados("level_05", im.antecipar(partida, [9, 10, 11]))
    assert (d.estado, d.estrelas, d.vidas) == ("won", 2, 17)


@pytest.mark.lento
def test_ajustar_grava_partida_que_a_repeticao_reproduz_exatamente(partida, tmp_path):
    r = im.ajustar("level_05", partida, max_avaliacoes=6, tempo_limite=600)
    ajustada = r["partida"]
    assert ajustada["ajuste"]["antecipadas"] == r["antecipadas"]
    (tmp_path / NOME_L5).write_text(json.dumps(ajustada), encoding="utf-8")
    (rep,) = im.repeticoes("level_05", tmp_path)
    assert im._resumo_repeticao(rep) == r["repeticao"] == ajustada["ajuste"]["repeticao"]
    # a busca nunca fica pior que a repetição sem ajuste
    assert im._nota(rep) >= im._nota(im.repetir_dados("level_05", partida))
    # com ao menos 1 estrela a pasta ajustada alimenta demonstracoes(pasta=...)
    if rep.estado == "won" and rep.estrelas >= 1:
        assert [d.arquivo for d in im.demonstracoes("level_05", tmp_path, 1)] == [NOME_L5]


def test_treinar_fase_pasta_partidas_vai_para_a_config_e_para_o_retomar(tmp_path, monkeypatch):
    import monstervale_ia.ppo as ppo
    script = _ferramenta("treinar_fase")
    monkeypatch.setattr(script, "RAIZ", tmp_path)
    configs = []
    monkeypatch.setattr(ppo, "treinar", lambda fabrica, tipos, config, **kw: configs.append(config) or (None, []))
    outra = tmp_path / "outras"
    monkeypatch.setattr(sys, "argv", ["x", "--fase", "level_05", "--nome", "t", "--passos", "10",
                                      "--imitacao-coef", "0.5", "--pasta-partidas", str(outra)])
    script.principal()
    assert configs[-1].demos_imitacao == {"fase": "level_05", "estrelas_minimas": 3, "pasta": str(outra)}
    pasta = tmp_path / "resultados" / "treinos" / "t"
    (pasta / "config.json").write_text(json.dumps(asdict(configs[-1])), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["x", "--nome", "t", "--retomar", "--pasta-partidas", str(tmp_path / "x")])
    script.principal()
    assert configs[-1].demos_imitacao["pasta"] == str(outra)


def test_treinar_fase_sem_a_flag_a_config_e_a_de_antes(tmp_path, monkeypatch):
    import monstervale_ia.ppo as ppo
    script = _ferramenta("treinar_fase")
    monkeypatch.setattr(script, "RAIZ", tmp_path)
    configs = []
    monkeypatch.setattr(ppo, "treinar", lambda fabrica, tipos, config, **kw: configs.append(config) or (None, []))
    monkeypatch.setattr(sys, "argv", ["x", "--fase", "level_02", "--nome", "t", "--passos", "10", "--imitacao-coef", "0.5"])
    script.principal()
    assert configs[-1].demos_imitacao == {"fase": "level_02", "estrelas_minimas": 3}
    # passar o próprio padrão também não muda nada
    monkeypatch.setattr(sys, "argv", ["x", "--fase", "level_02", "--nome", "u", "--passos", "10", "--imitacao-coef", "0.5",
                                      "--pasta-partidas", str(im.PASTA_PARTIDAS)])
    script.principal()
    assert configs[-1].demos_imitacao == {"fase": "level_02", "estrelas_minimas": 3}


def test_imitar_pasta_partidas_escolhe_as_partidas(tmp_path, monkeypatch):
    script = _ferramenta("imitar")
    monkeypatch.setattr(script, "RAIZ", tmp_path)
    vistas = []
    monkeypatch.setattr(im, "repeticoes", lambda fase, pasta=im.PASTA_PARTIDAS: vistas.append(Path(pasta)) or [])
    for extra in ([], ["--pasta-partidas", str(tmp_path / "vazia")]):
        monkeypatch.setattr(sys, "argv", ["x", "--fase", "level_02", "--nome", "n", *extra])
        with pytest.raises(SystemExit):  # sem demonstrações: sai antes de treinar
            script.principal()
    assert vistas == [im.PASTA_PARTIDAS, tmp_path / "vazia"]


@pytest.mark.lento
def test_partida_ajustada_da_level_05_versionada_da_3_estrelas():
    pasta = RAIZ / "dados" / "partidas_ajustadas"
    (d,) = im.demonstracoes("level_05", pasta, 3)
    assert (d.estado, d.estrelas, d.vidas) == ("won", 3, 19)
    ajuste = json.loads((pasta / NOME_L5).read_text(encoding="utf-8"))["ajuste"]
    assert ajuste["antecipadas"] == [5, 9, 10, 11] and ajuste["original"] == NOME_L5
