"""Etapa D: pontos de parada por ouro (ganho_ouro_parada, max_pontos_ouro, intervalo_min_ouro) nas ferramentas."""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch

from monstervale_ia import imitacao as im
from monstervale_ia.agente_rede import exportar_partida_gulosa, fabrica_agente, pontos_da_rede
from monstervale_ia.ambiente import TIPOS_POR_CELULA, AmbienteMonstervale
from monstervale_ia.avaliacao import (
    PADRAO_PONTOS, adicionar_flags_pontos, ambiente, avaliar, pontos_dos_argumentos, so_pontos_diferentes,
)
from monstervale_ia.ppo import criar_rede

RAIZ = Path(__file__).resolve().parent.parent
FASE = "level_01"
PARTIDA = im.PASTA_PARTIDAS / "partida_2026-11-06_13-21-26_level_01.json"
PEQUENA = dict(largura=8, camadas=2, oculta=8)
PONTOS = {"ganho_ouro_parada": 1, "max_pontos_ouro": 200, "intervalo_min_ouro": 15}


def _script(nome: str):
    spec = importlib.util.spec_from_file_location(f"{nome}_teste_pontos", RAIZ / "ferramentas" / f"{nome}.py")
    modulo = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = modulo
    spec.loader.exec_module(modulo)
    return modulo


@pytest.fixture(scope="module")
def rede_c2(tmp_path_factory):
    pasta = tmp_path_factory.mktemp("rede_pontos")
    torch.manual_seed(0)
    rede = criar_rede(AmbienteMonstervale(FASE, decidir_no_surgimento=True), TIPOS_POR_CELULA, **PEQUENA)
    caminho = pasta / "c2.pt"
    torch.save({"rede": rede.state_dict(), "config": {"rede": PEQUENA}}, caminho)
    return caminho


def test_padroes_dos_pontos_nao_mudam_nada():
    env = AmbienteMonstervale(FASE, decidir_no_surgimento=True, decidir_por_ouro=True)
    assert {k: getattr(env, k) for k in PADRAO_PONTOS} == PADRAO_PONTOS  # os padrões daqui = os do ambiente
    assert so_pontos_diferentes(PADRAO_PONTOS) == {} and so_pontos_diferentes(None) == {}
    assert so_pontos_diferentes({**PADRAO_PONTOS, "max_pontos_ouro": 9, "x": 1}) == {"max_pontos_ouro": 9}
    padrao = ambiente(FASE, decidir_no_surgimento=True, decidir_por_ouro=True, pontos=PADRAO_PONTOS)
    assert {k: getattr(padrao, k) for k in PADRAO_PONTOS} == PADRAO_PONTOS


def test_ambiente_recebe_os_pontos_so_no_modo_por_ouro():
    env = ambiente(FASE, decidir_no_surgimento=True, decidir_por_ouro=True, pontos=PONTOS)
    assert (env.ganho_ouro_parada, env.max_pontos_ouro, env.intervalo_min_ouro) == (1, 200, 15)
    sem = ambiente(FASE, decidir_no_surgimento=True, pontos=PONTOS)  # C3 desligado: pontos ignorados
    assert sem.max_pontos_ouro == 6


def test_resolucao_flag_config_ambiente_json(rede_c2, tmp_path):
    assert pontos_da_rede(rede_c2) == {}
    arquivo = rede_c2.parent / "ambiente.json"
    arquivo.write_text(json.dumps({"fase": FASE, "max_pontos_ouro": 50, "intervalo_min_ouro": 30}), encoding="utf-8")
    try:
        assert pontos_da_rede(rede_c2) == {"max_pontos_ouro": 50, "intervalo_min_ouro": 30}
        # flag manda sobre o ambiente.json, chave a chave; None = não dada; valor igual ao padrão também vale
        flags = {"max_pontos_ouro": 7, "intervalo_min_ouro": None, "ganho_ouro_parada": 1}
        assert pontos_da_rede(rede_c2, flags) == {"max_pontos_ouro": 7, "intervalo_min_ouro": 30, "ganho_ouro_parada": 1}
        assert pontos_da_rede(rede_c2, {"max_pontos_ouro": 6}) == {"intervalo_min_ouro": 30}
        # a config do .pt manda sobre o ambiente.json
        com_config = tmp_path / "com_config.pt"
        salvo = torch.load(rede_c2, weights_only=False)
        salvo["config"] = {**salvo["config"], "max_pontos_ouro": 99}
        torch.save(salvo, com_config)
        (tmp_path / "ambiente.json").write_text(arquivo.read_text(encoding="utf-8"), encoding="utf-8")
        assert pontos_da_rede(com_config) == {"max_pontos_ouro": 99, "intervalo_min_ouro": 30}
        assert pontos_da_rede(com_config, {"max_pontos_ouro": 3})["max_pontos_ouro"] == 3
    finally:
        arquivo.unlink()


def test_flags_e_config_pontos_da_linha_de_comando(tmp_path):
    parser = argparse.ArgumentParser()
    adicionar_flags_pontos(parser)
    assert pontos_dos_argumentos(parser.parse_args([])) == {}
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"fase": FASE, "parametros": PONTOS}), encoding="utf-8")
    assert pontos_dos_argumentos(parser.parse_args(["--config-pontos", str(config)])) == PONTOS
    args = parser.parse_args(["--config-pontos", str(config), "--max-pontos-ouro", "10", "--ganho-ouro-parada", "2"])
    assert pontos_dos_argumentos(args) == {"ganho_ouro_parada": 2, "max_pontos_ouro": 10, "intervalo_min_ouro": 15}


def test_exportacao_repassa_os_pontos(rede_c2, tmp_path, monkeypatch):
    import monstervale_ia.agente_rede as ar

    vistos = []
    original = ar.ambiente
    monkeypatch.setattr(ar, "ambiente", lambda *a, **k: vistos.append(k.get("pontos")) or original(*a, **k))
    exportar_partida_gulosa(rede_c2, FASE, tmp_path / "p.json", decidir_por_ouro=True, pontos=PONTOS)
    assert vistos == [PONTOS]


def test_avaliacao_paralela_com_pontos_usa_spawn(rede_c2):
    r = avaliar(FASE, "x", fabrica_agente(rede_c2, FASE, True), [0, 1], processos=2, decidir_no_surgimento=True,
                decidir_por_ouro=True, pontos={"max_pontos_ouro": 1})
    assert r.partidas == 2


def test_clonagem_grava_os_pontos_na_config(rede_c2, tmp_path):
    demo = im.demonstracao_humana_c3(FASE, PARTIDA)
    campos = ("grid", "globais", "mascaras", "acoes", "recompensas")
    demos = tmp_path / "demos.pt"
    im.salvar_demos([im.Demonstracao(**{**demo.__dict__, **{c: getattr(demo, c)[:8] for c in campos}})], demos)
    clonar = _script("clonar_demo")
    saida = tmp_path / "clone.pt"
    clonar.clonar(rede_c2, demos, FASE, saida, epocas=1, decidir_por_ouro=True, pontos=PONTOS)
    config = torch.load(saida, weights_only=False)["config"]
    assert {k: config[k] for k in PONTOS} == PONTOS and config["decidir_por_ouro"] is True
    assert pontos_da_rede(saida) == PONTOS
    assert pontos_da_rede(saida, {"max_pontos_ouro": 6}) == {"ganho_ouro_parada": 1, "intervalo_min_ouro": 15}
    clonar.clonar(rede_c2, demos, FASE, tmp_path / "sem.pt", epocas=1, decidir_por_ouro=True)  # sem pontos
    assert "max_pontos_ouro" not in torch.load(tmp_path / "sem.pt", weights_only=False)["config"]


def test_treino_minusculo_com_pontos(tmp_path, monkeypatch):
    rede = criar_rede(AmbienteMonstervale(FASE, decidir_no_surgimento=True), TIPOS_POR_CELULA)
    inicial = tmp_path / "inicial.pt"
    torch.save({"rede": rede.state_dict(), "config": {"rede": {}}}, inicial)
    t = _script("treinar_fase")
    monkeypatch.setattr(t, "RAIZ", tmp_path)
    base = ["x", "--fase", FASE, "--passos", "256", "--ambientes", "2", "--passos-por-coleta", "64",
            "--avaliar-a-cada", "1000", "--decidir-no-surgimento", "--decidir-por-ouro", "--partir-de", str(inicial)]
    monkeypatch.setattr(sys, "argv", [*base, "--nome", "pts", "--ganho-ouro-parada", "1", "--max-pontos-ouro", "200",
                                      "--intervalo-min-ouro", "15"])
    t.principal()
    pasta = tmp_path / "resultados" / "treinos" / "pts"
    lido = t.ler_ambiente(pasta)
    assert {k: lido[k] for k in PONTOS} == PONTOS
    assert {k: t.opcoes_do_ambiente(lido)[k] for k in PONTOS} == PONTOS
    assert pontos_da_rede(pasta / "rede.pt") == PONTOS  # via ambiente.json ao lado
    monkeypatch.setattr(sys, "argv", [*base, "--nome", "padrao"])  # padrões: ambiente.json não ganha as chaves
    t.principal()
    bruto = json.loads((tmp_path / "resultados" / "treinos" / "padrao" / "ambiente.json").read_text(encoding="utf-8"))
    assert not set(PONTOS) & set(bruto)
    monkeypatch.setattr(sys, "argv", ["x", "--fase", FASE, "--nome", "e", "--decidir-no-surgimento",
                                      "--max-pontos-ouro", "5"])  # pontos sem --decidir-por-ouro: erro
    with pytest.raises(SystemExit):
        t.principal()


def _rede_com_pontos(rede_c2, destino, **config):
    salvo = torch.load(rede_c2, weights_only=False)
    salvo["config"] = {**salvo["config"], **config}
    torch.save(salvo, destino)
    return destino


def test_avaliar_rede_usa_os_mesmos_pontos_na_avaliacao_e_na_exportacao(rede_c2, tmp_path, monkeypatch):
    """Flag igual ao padrão sobre rede com config não padrão: avaliação e exportação veem os mesmos pontos."""
    from types import SimpleNamespace

    rede = _rede_com_pontos(rede_c2, tmp_path / "r200.pt", decidir_por_ouro=True, **PONTOS)
    av = _script("avaliar_agente")
    resultado = SimpleNamespace(partidas=1, linha=lambda: "")
    veredito = SimpleNamespace(dominada=True, gulosa_venceu_3_estrelas=True, tres_estrelas_sorteada=1.0, minimo=0.97)
    efetivos = {}

    def espia(nome):
        def falso(caminho, *a, pontos=None, pontos_resolvidos=None, **k):
            # o que a função de fato usaria: resolvido já vale como está; senão resolve como pontos_da_rede
            efetivos[nome] = pontos_resolvidos if pontos_resolvidos is not None else pontos_da_rede(caminho, pontos)
            if nome == "criterio":
                return resultado, resultado, veredito
            return resultado if nome == "robustez" else tmp_path / "p.json"
        return falso

    monkeypatch.setattr(av, "criterio_dominada", espia("criterio"))
    monkeypatch.setattr(av, "robustez_gulosa", espia("robustez"))
    monkeypatch.setattr(av, "exportar_partida_gulosa", espia("exportacao"))
    monkeypatch.setattr(av, "avaliar", lambda *a, **k: resultado)
    monkeypatch.setattr(av, "comparar_com_humano", lambda *a, **k: None)
    monkeypatch.setattr(av, "asdict", lambda x: {})
    dados = av.avaliar_rede(rede, FASE, 1, tmp_path / "saida", pontos={"max_pontos_ouro": 6})  # 6 = padrão
    assert efetivos["criterio"] == efetivos["robustez"] == efetivos["exportacao"] == {
        "ganho_ouro_parada": 1, "intervalo_min_ouro": 15}  # max_pontos_ouro 6 (flag) venceu os 200 da config
    assert dados["pontos_ouro"] == efetivos["exportacao"]


def test_exportacao_com_pontos_resolvidos_nao_resolve_de_novo(rede_c2, tmp_path, monkeypatch):
    import monstervale_ia.agente_rede as ar

    rede = _rede_com_pontos(rede_c2, tmp_path / "r200.pt", decidir_por_ouro=True, **PONTOS)
    vistos = []
    original = ar.ambiente
    monkeypatch.setattr(ar, "ambiente", lambda *a, **k: vistos.append(k.get("pontos")) or original(*a, **k))
    exportar_partida_gulosa(rede, FASE, tmp_path / "p.json", decidir_por_ouro=True, pontos_resolvidos={})
    assert vistos == [{}]  # {} = padrão do ambiente, não os 200 da config do .pt


def test_treino_herda_os_pontos_da_rede_de_partida(rede_c2, tmp_path, monkeypatch, capsys):
    t = _script("treinar_fase")
    padrao = criar_rede(AmbienteMonstervale(FASE, decidir_no_surgimento=True), TIPOS_POR_CELULA)  # arquitetura do treino
    torch.save({"rede": padrao.state_dict(), "config": {"rede": {}, "decidir_por_ouro": True, **PONTOS}}, tmp_path / "clonada.pt")
    rede = tmp_path / "clonada.pt"
    assert t.herdar_pontos(str(rede), False, {}) == (True, PONTOS)
    assert t.herdar_pontos(str(rede), False, {"max_pontos_ouro": 6}) == (
        True, {"ganho_ouro_parada": 1, "intervalo_min_ouro": 15})
    assert t.herdar_pontos(None, False, {}) == (False, {})  # sem --partir-de: nada herdado
    assert t.herdar_pontos(str(rede_c2), False, {}) == (False, {})  # rede sem config de pontos: continua esparso
    monkeypatch.setattr(t, "RAIZ", tmp_path)
    base = ["x", "--fase", FASE, "--passos", "256", "--ambientes", "2", "--passos-por-coleta", "64",
            "--avaliar-a-cada", "1000", "--partir-de", str(rede)]
    monkeypatch.setattr(sys, "argv", [*base, "--nome", "herda"])  # nenhuma flag de pontos
    t.principal()
    bruto = json.loads((tmp_path / "resultados" / "treinos" / "herda" / "ambiente.json").read_text(encoding="utf-8"))
    assert bruto["decidir_por_ouro"] is True and bruto["decidir_no_surgimento"] is True
    assert {k: bruto[k] for k in PONTOS} == PONTOS
    assert "ambiente do treino" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", [*base, "--nome", "flag", "--max-pontos-ouro", "6"])  # a flag vence a herança
    t.principal()
    bruto = json.loads((tmp_path / "resultados" / "treinos" / "flag" / "ambiente.json").read_text(encoding="utf-8"))
    assert "max_pontos_ouro" not in bruto and bruto["ganho_ouro_parada"] == 1 and bruto["intervalo_min_ouro"] == 15
