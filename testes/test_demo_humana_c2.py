"""Etapa C2: demonstração da partida humana no modo "decidir no surgimento" (1982 ações)."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from monstervale_ia import imitacao as im
from monstervale_ia.ambiente import ACAO_ESPERAR, TIPOS_POR_CELULA, AmbienteMonstervale
from monstervale_ia.ppo import criar_rede

RAIZ = Path(__file__).resolve().parent.parent
FASE = "level_01"
PARTIDA = im.PASTA_PARTIDAS / "partida_2026-11-06_13-21-26_level_01.json"


def _script(nome: str):
    spec = importlib.util.spec_from_file_location(f"{nome}_teste_c2", RAIZ / "ferramentas" / f"{nome}.py")
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


@pytest.fixture(scope="module")
def demo():
    return im.demonstracao_humana_c2(FASE, PARTIDA)


def test_a_partida_humana_vence_rapido(demo):
    assert demo.estado == "won" and demo.estrelas == 3
    assert demo.vidas >= 18
    assert demo.quadros / 3600 < 4.5
    assert demo.resultado_humano == "won" and demo.estrelas_humano == 3 and demo.vidas_humano == 20


def test_acoes_e_mascaras_tem_1982_colunas_e_sao_permitidas(demo):
    n = len(demo)
    assert demo.mascaras.shape == (n, 1982)
    assert demo.grid.shape[0] == demo.globais.shape[0] == len(demo.recompensas) == n
    assert demo.acoes.min() >= 0 and demo.acoes.max() < 1982
    assert all(demo.mascaras[i, demo.acoes[i]] for i in range(n))
    assert ACAO_ESPERAR in demo.acoes and 1980 in demo.acoes


def test_salvar_e_carregar_mantem_tudo(demo, tmp_path):
    caminho = tmp_path / "demos.pt"
    im.salvar_demos([demo], caminho)
    (lida,) = im.carregar_demos(caminho)
    for campo in ("grid", "globais", "mascaras", "acoes", "recompensas"):
        assert np.array_equal(getattr(demo, campo), getattr(lida, campo))
    for campo in ("arquivo", "estado", "estrelas", "vidas", "feitas", "invalidas", "quadros",
                  "resultado_humano", "estrelas_humano", "vidas_humano"):
        assert getattr(demo, campo) == getattr(lida, campo)


def test_ferramenta_imprime_e_grava(tmp_path, monkeypatch, capsys):
    saida = tmp_path / "d.pt"
    monkeypatch.setattr(sys, "argv", ["x", FASE, str(PARTIDA), "--saida", str(saida)])
    _script("demo_humana_c2").principal()
    texto = capsys.readouterr().out
    assert "won" in texto and "3★" in texto and "pendentes" in texto
    assert len(im.carregar_demos(saida)) == 1


def test_treino_minusculo_com_demos_e_esperar(demo, tmp_path, monkeypatch):
    rede = criar_rede(AmbienteMonstervale(FASE, decidir_no_surgimento=True), TIPOS_POR_CELULA)
    inicial = tmp_path / "inicial.pt"
    torch.save({"rede": rede.state_dict(), "config": {"rede": {}}}, inicial)
    demos = tmp_path / "demos.pt"
    im.salvar_demos([demo], demos)
    t = _script("treinar_fase")
    monkeypatch.setattr(t, "RAIZ", tmp_path)
    monkeypatch.setattr(sys, "argv", [
        "x", "--fase", FASE, "--nome", "mini", "--passos", "256", "--ambientes", "2", "--passos-por-coleta", "64",
        "--avaliar-a-cada", "1000", "--decidir-no-surgimento", "--partir-de", str(inicial),
        "--demos", str(demos), "--imitacao-coef", "0.3"])
    t.principal()
    assert (tmp_path / "resultados" / "treinos" / "mini" / "ambiente.json").exists()
