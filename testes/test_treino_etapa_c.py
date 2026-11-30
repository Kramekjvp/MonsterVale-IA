"""Etapa C1 no script de treino: recompensa de tempo, portão da melhor rede e demonstração da própria rede."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from monstervale_ia import imitacao as im
from monstervale_ia.ambiente import ACAO_CHAMAR, TIPOS_POR_CELULA, AmbienteMonstervale, Recompensas
from monstervale_ia.ppo import criar_rede

RAIZ = Path(__file__).resolve().parent.parent


def _script(nome: str):
    spec = importlib.util.spec_from_file_location(f"{nome}_teste", RAIZ / "ferramentas" / f"{nome}.py")
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


def _treinar_falso(monkeypatch, capturado):
    import monstervale_ia.ppo as ppo

    def falso(fabrica, tipos, config, avaliacao=None, retomar=False):
        capturado.append((fabrica, avaliacao, retomar, config))
        return None, []

    monkeypatch.setattr(ppo, "treinar", falso)


# --- escolha da chave e do portão -----------------------------------------------------------


def test_sem_peso_de_tempo_chave_e_portao_sao_os_de_antes():
    t = _script("treinar_fase")
    assert t.escolher_chave_e_portao(0.0) == ("janela/tres_estrelas", {})
    assert t.escolher_chave_e_portao(0.0, 0.9, 20) == ("janela/tres_estrelas", {})


def test_com_peso_de_tempo_a_chave_e_a_rapidez_e_o_portao_segue_as_flags():
    t = _script("treinar_fase")
    assert t.escolher_chave_e_portao(0.1) == ("avaliacao/rapidez", {"avaliacao/estrelas": 3})
    assert t.escolher_chave_e_portao(0.1, 0.9) == (
        "avaliacao/rapidez", {"avaliacao/estrelas": 3, "janela/tres_estrelas": 0.9})
    assert t.escolher_chave_e_portao(0.1, 0.0, 20) == (
        "avaliacao/rapidez", {"avaliacao/estrelas": 3, "avaliacao/vidas": 20})
    assert t.escolher_chave_e_portao(0.1, 0.9, 20)[1] == {
        "avaliacao/estrelas": 3, "janela/tres_estrelas": 0.9, "avaliacao/vidas": 20}


# --- ambiente.json com recompensas ------------------------------------------------------------


def test_ambiente_json_antigo_sem_recompensas_vira_o_padrao(tmp_path):
    t = _script("treinar_fase")
    (tmp_path / "ambiente.json").write_text(json.dumps({"fase": "level_01"}), encoding="utf-8")
    amb = t.ler_ambiente(tmp_path)
    assert Recompensas(**amb["recompensas"]) == Recompensas()
    assert t.opcoes_do_ambiente(amb)["recompensas"] == Recompensas()
    (tmp_path / "ambiente.json").unlink()
    (tmp_path / "fase.txt").write_text("level_01", encoding="utf-8")
    assert t.opcoes_do_ambiente(t.ler_ambiente(tmp_path))["recompensas"] == Recompensas()


def test_ida_e_volta_do_ambiente_json_com_recompensas(tmp_path, monkeypatch):
    t = _script("treinar_fase")
    monkeypatch.setattr(t, "RAIZ", tmp_path)
    capturado = []
    _treinar_falso(monkeypatch, capturado)
    monkeypatch.setattr(sys, "argv", ["x", "--fase", "level_01", "--nome", "r", "--passos", "10",
                                      "--peso-tempo", "0.1", "--tempo-referencia", "300", "--bonus-perfeita", "0.25",
                                      "--portao-tres-estrelas", "0.9", "--portao-vidas", "20"])
    t.principal()
    esperado = Recompensas(tempo=0.1, tempo_referencia=300.0, perfeita=0.25)
    fabrica, avaliacao, _, config = capturado[-1]
    assert fabrica.keywords["recompensas"] == esperado
    assert avaliacao.keywords["recompensas"] == esperado
    assert config.chave_melhor == "avaliacao/rapidez"
    assert config.portao_melhor == {"avaliacao/estrelas": 3, "janela/tres_estrelas": 0.9, "avaliacao/vidas": 20}
    pasta = tmp_path / "resultados" / "treinos" / "r"
    assert json.loads((pasta / "ambiente.json").read_text(encoding="utf-8"))["recompensas"]["tempo"] == 0.1
    assert Recompensas(**t.ler_ambiente(pasta)["recompensas"]) == esperado

    # --retomar usa as recompensas salvas
    from dataclasses import asdict
    (pasta / "config.json").write_text(json.dumps(asdict(config)), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["x", "--nome", "r", "--retomar", "--peso-tempo", "9"])
    t.principal()
    assert capturado[-1][0].keywords["recompensas"] == esperado
    assert capturado[-1][2] is True


def test_sem_flags_novas_o_ambiente_json_nao_ganha_a_chave(tmp_path, monkeypatch):
    t = _script("treinar_fase")
    monkeypatch.setattr(t, "RAIZ", tmp_path)
    capturado = []
    _treinar_falso(monkeypatch, capturado)
    monkeypatch.setattr(sys, "argv", ["x", "--fase", "level_01", "--nome", "a", "--passos", "10"])
    t.principal()
    dados = json.loads((tmp_path / "resultados" / "treinos" / "a" / "ambiente.json").read_text(encoding="utf-8"))
    assert "recompensas" not in dados
    assert capturado[-1][3].chave_melhor == "janela/tres_estrelas"
    assert capturado[-1][3].portao_melhor == {}


def test_peso_de_tempo_sem_partir_de_nem_referencia_da_erro_claro(tmp_path, monkeypatch, capsys):
    t = _script("treinar_fase")
    monkeypatch.setattr(t, "RAIZ", tmp_path)
    monkeypatch.setattr(sys, "argv", ["x", "--fase", "level_01", "--nome", "e", "--peso-tempo", "0.1"])
    with pytest.raises(SystemExit):
        t.principal()
    assert "--partir-de" in capsys.readouterr().err


def test_demos_vira_demos_imitacao(tmp_path, monkeypatch):
    t = _script("treinar_fase")
    monkeypatch.setattr(t, "RAIZ", tmp_path)
    capturado = []
    _treinar_falso(monkeypatch, capturado)
    monkeypatch.setattr(sys, "argv", ["x", "--fase", "level_01", "--nome", "d", "--passos", "10",
                                      "--imitacao-coef", "0.5", "--demos", "x/demos.pt"])
    t.principal()
    assert capturado[-1][3].demos_imitacao == "x/demos.pt"


# --- avaliar_gulosa ------------------------------------------------------------------------------


def test_avaliar_gulosa_devolve_minutos_e_rapidez():
    t = _script("treinar_fase")
    rede = criar_rede(AmbienteMonstervale("level_01"), TIPOS_POR_CELULA)
    r = t.avaliar_gulosa(rede, 0, "level_01", Recompensas(tempo=0.1, tempo_referencia=300.0))
    assert r["minutos"] > 0
    assert r["rapidez"] == -r["minutos"]
    assert "retorno" in r and "vidas" in r


# --- demonstração da rede --------------------------------------------------------------------------


def test_demonstracao_da_rede_e_coerente_e_carrega(tmp_path):
    rede = criar_rede(AmbienteMonstervale("level_01"), TIPOS_POR_CELULA)
    demo = im.demonstracao_da_rede(rede, "level_01", arquivo="rede_teste.pt")
    n = len(demo)
    assert n > 0
    assert demo.grid.shape[0] == demo.globais.shape[0] == demo.mascaras.shape[0] == len(demo.acoes) == len(demo.recompensas) == n
    assert demo.estado in ("won", "lost")
    assert demo.acoes[-1] == ACAO_CHAMAR  # a partida só termina ao chamar a última onda
    assert all(demo.mascaras[i, demo.acoes[i]] for i in range(n))
    assert demo.resultado_humano == demo.estado and demo.estrelas_humano == demo.estrelas
    assert demo.quadros > 0
    caminho = tmp_path / "demos.pt"
    im.salvar_demos([demo], caminho)
    grid, glob, mascara, acao = im.tensores_das_demos(str(caminho), 0.999, "cpu")
    assert acao.shape[0] == n


def test_demo_da_rede_script_grava_e_imprime(tmp_path, monkeypatch, capsys):
    import torch

    d = _script("demo_da_rede")
    rede = criar_rede(AmbienteMonstervale("level_01"), TIPOS_POR_CELULA)
    pt = tmp_path / "rede.pt"
    torch.save({"rede": rede.state_dict(), "config": {}}, pt)
    saida = tmp_path / "sub" / "demo.pt"
    monkeypatch.setattr(sys, "argv", ["x", str(pt), "--fase", "level_01", "--saida", str(saida)])
    d.principal()
    assert "passos" in capsys.readouterr().out
    (demo,) = im.carregar_demos(saida)
    assert demo.arquivo == str(pt)
