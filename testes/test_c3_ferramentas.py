"""Etapa C3: demonstração humana por ouro, clonagem, treino minúsculo e modo da rede nas ferramentas."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch

from monstervale_ia import imitacao as im
from monstervale_ia.agente_rede import exportar_partida_gulosa, por_ouro_da_rede
from monstervale_ia.ambiente import ACAO_CHAMAR, ACAO_ESPERAR, TIPOS_POR_CELULA, AmbienteMonstervale
from monstervale_ia.avaliacao import ambiente
from monstervale_ia.ppo import criar_rede

RAIZ = Path(__file__).resolve().parent.parent
FASE = "level_01"
PARTIDA = im.PASTA_PARTIDAS / "partida_2026-11-06_13-21-26_level_01.json"
PEQUENA = dict(largura=8, camadas=2, oculta=8)


def _script(nome: str):
    spec = importlib.util.spec_from_file_location(f"{nome}_teste_c3", RAIZ / "ferramentas" / f"{nome}.py")
    modulo = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = modulo
    spec.loader.exec_module(modulo)
    return modulo


@pytest.fixture(scope="module")
def demo():
    return im.demonstracao_humana_c3(FASE, PARTIDA)


@pytest.fixture(scope="module")
def rede_c2(tmp_path_factory):
    pasta = tmp_path_factory.mktemp("rede_c3")
    torch.manual_seed(0)
    rede = criar_rede(AmbienteMonstervale(FASE, decidir_no_surgimento=True), TIPOS_POR_CELULA, **PEQUENA)
    caminho = pasta / "c2.pt"
    torch.save({"rede": rede.state_dict(), "config": {"rede": PEQUENA}}, caminho)
    return caminho


def test_demo_c3_da_f1_continua_vencendo(demo):
    assert demo.estado == "won" and demo.estrelas == 3
    assert demo.vidas >= 18
    assert demo.mascaras.shape[1] == 1982 and demo.globais.shape[1] == 32
    assert demo.mascaras[range(len(demo)), demo.acoes].all()  # toda ação da demonstração era permitida
    assert demo.feitas >= 8


def test_demo_c3_chama_e_espera(demo):
    assert (demo.acoes == ACAO_CHAMAR).sum() >= 1
    assert (demo.acoes == ACAO_ESPERAR).sum() >= 1


def test_ferramenta_demo_modo_c3(tmp_path, monkeypatch, capsys):
    saida = tmp_path / "d.pt"
    monkeypatch.setattr(sys, "argv", ["x", FASE, str(PARTIDA), "--modo", "c3", "--saida", str(saida)])
    _script("demo_humana_c2").principal()
    assert "won" in capsys.readouterr().out
    assert len(im.carregar_demos(saida)) == 1


def test_clonagem_chega_a_100_por_cento(demo, rede_c2, tmp_path):
    clonar = _script("clonar_demo")
    demos = tmp_path / "demos.pt"
    campos = ("grid", "globais", "mascaras", "acoes", "recompensas")
    pequena = im.Demonstracao(**{**demo.__dict__, **{c: getattr(demo, c)[:30] for c in campos}})
    im.salvar_demos([pequena], demos)
    saida = tmp_path / "clone.pt"
    r = clonar.clonar(rede_c2, demos, FASE, saida, epocas=1500, coef_valor=0.5, decidir_por_ouro=True)
    assert r["historico"][-1]["acuracia"] == 1.0
    assert torch.load(saida, weights_only=False)["config"]["decidir_por_ouro"] is True
    assert por_ouro_da_rede(saida) is True
    assert por_ouro_da_rede(saida, explicito=False) is False


def test_modo_da_rede_vem_do_ambiente_json_ou_da_flag(rede_c2):
    assert por_ouro_da_rede(rede_c2) is False  # nada gravado
    arquivo = rede_c2.parent / "ambiente.json"
    arquivo.write_text(json.dumps({"fase": FASE, "decidir_por_ouro": True}), encoding="utf-8")
    try:
        assert por_ouro_da_rede(rede_c2) is True
        assert por_ouro_da_rede(rede_c2, explicito=False) is False
    finally:
        arquivo.unlink()


def test_exportacao_gulosa_usa_o_modo_c3(rede_c2, tmp_path, monkeypatch):
    import monstervale_ia.agente_rede as ar

    vistos = []
    original = ar.ambiente

    def espiao(*a, **k):
        vistos.append(k.get("decidir_por_ouro"))
        return original(*a, **k)

    monkeypatch.setattr(ar, "ambiente", espiao)
    exportar_partida_gulosa(rede_c2, FASE, tmp_path / "p.json", decidir_por_ouro=True)
    assert vistos == [True]
    assert ambiente(FASE, decidir_no_surgimento=True, decidir_por_ouro=True).decidir_por_ouro


def test_treino_minusculo_com_decidir_por_ouro(tmp_path, monkeypatch):
    rede = criar_rede(AmbienteMonstervale(FASE, decidir_no_surgimento=True), TIPOS_POR_CELULA)
    inicial = tmp_path / "inicial.pt"
    torch.save({"rede": rede.state_dict(), "config": {"rede": {}}}, inicial)
    t = _script("treinar_fase")
    monkeypatch.setattr(t, "RAIZ", tmp_path)
    monkeypatch.setattr(sys, "argv", [
        "x", "--fase", FASE, "--nome", "mini", "--passos", "256", "--ambientes", "2", "--passos-por-coleta", "64",
        "--avaliar-a-cada", "1000", "--decidir-no-surgimento", "--decidir-por-ouro", "--partir-de", str(inicial)])
    t.principal()
    pasta = tmp_path / "resultados" / "treinos" / "mini"
    ambiente_lido = t.ler_ambiente(pasta)
    assert ambiente_lido["decidir_por_ouro"] is True
    assert t.opcoes_do_ambiente(ambiente_lido)["decidir_por_ouro"] is True
    assert por_ouro_da_rede(pasta / "rede.pt") is True
    # ambiente.json antigo (sem a chave): desligado, e a fábrica não recebe a opção
    (tmp_path / "antigo").mkdir()
    (tmp_path / "antigo" / "ambiente.json").write_text(json.dumps({"fase": FASE}), encoding="utf-8")
    lido = t.ler_ambiente(tmp_path / "antigo")
    assert lido["decidir_por_ouro"] is False and "decidir_por_ouro" not in t.opcoes_do_ambiente(lido)


def test_decidir_por_ouro_sem_surgimento_e_erro(monkeypatch, tmp_path):
    t = _script("treinar_fase")
    monkeypatch.setattr(t, "RAIZ", tmp_path)
    monkeypatch.setattr(sys, "argv", ["x", "--fase", FASE, "--nome", "e", "--decidir-por-ouro"])
    with pytest.raises(SystemExit):
        t.principal()


def test_flag_por_ouro_em_rede_antiga_da_mensagem_clara(tmp_path):
    rede = criar_rede(AmbienteMonstervale(FASE), TIPOS_POR_CELULA, **PEQUENA)
    antiga = tmp_path / "antiga.pt"
    torch.save({"rede": rede.state_dict(), "config": {"rede": PEQUENA}}, antiga)
    with pytest.raises(ValueError, match="modo antigo"):
        por_ouro_da_rede(antiga, True)
    assert por_ouro_da_rede(antiga, False) is False
    assert por_ouro_da_rede(antiga) is False
