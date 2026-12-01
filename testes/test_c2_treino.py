"""Etapa C2: modo "decidir no surgimento" no treino, na avaliação e na exportação (rápidos)."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from monstervale_ia import agente_rede
from monstervale_ia.agente_rede import carregar_rede, exportar_partida_gulosa, modo_da_rede
from monstervale_ia.agentes import jogar
from monstervale_ia.ambiente import ACAO_CHAMAR, ACAO_ESPERAR, TIPOS_POR_CELULA, AmbienteMonstervale
from monstervale_ia.avaliacao import CABECALHO, Resultado, ambiente, resumir
from monstervale_ia.ppo import criar_rede

RAIZ = Path(__file__).resolve().parent.parent
FASE = "level_01"
PEQUENA = dict(largura=8, camadas=2, oculta=8)


def _carregar_script(nome: str):
    spec = importlib.util.spec_from_file_location(nome, RAIZ / "ferramentas" / f"{nome}.py")
    modulo = importlib.util.module_from_spec(spec)
    sys.modules[nome] = modulo
    spec.loader.exec_module(modulo)
    return modulo


treinar_fase = _carregar_script("treinar_fase")
avaliar_agente = _carregar_script("avaliar_agente")
expandir_rede = _carregar_script("expandir_rede")


@pytest.fixture(scope="module")
def redes(tmp_path_factory):
    """Uma rede pequena do modo antigo e a mesma expandida para o modo C2."""
    pasta = tmp_path_factory.mktemp("redes_c2")
    torch.manual_seed(0)
    rede = criar_rede(AmbienteMonstervale(FASE), TIPOS_POR_CELULA, **PEQUENA)
    antiga = pasta / "antiga.pt"
    torch.save({"rede": rede.state_dict(), "config": {"rede": PEQUENA}}, antiga)
    nova = pasta / "nova.pt"
    expandir_rede.expandir_arquivo(antiga, nova, globais_novos=3, acoes_globais=2)
    return antiga, nova


# --- ambiente.json -----------------------------------------------------------------------------

def test_ambiente_json_ida_e_volta_com_a_opcao(tmp_path):
    (tmp_path / "ambiente.json").write_text(
        json.dumps({"fase": FASE, "bloqueio": [], "fracao_bloqueio": 0.0, "decidir_no_surgimento": True}),
        encoding="utf-8")
    ambiente_lido = treinar_fase.ler_ambiente(tmp_path)
    assert ambiente_lido["decidir_no_surgimento"] is True
    opcoes = treinar_fase.opcoes_do_ambiente(ambiente_lido)
    assert opcoes["decidir_no_surgimento"] is True
    env = AmbienteMonstervale(ambiente_lido["fase"], **opcoes)
    assert env.decidir_no_surgimento and env.action_space.n == ACAO_ESPERAR + 1


def test_ambiente_json_antigo_nao_liga_o_modo(tmp_path):
    (tmp_path / "ambiente.json").write_text(json.dumps({"fase": FASE}), encoding="utf-8")
    lido = treinar_fase.ler_ambiente(tmp_path)
    assert lido["decidir_no_surgimento"] is False
    assert "decidir_no_surgimento" not in treinar_fase.opcoes_do_ambiente(lido)
    (tmp_path / "ambiente.json").unlink()  # treino bem antigo: só fase.txt
    (tmp_path / "fase.txt").write_text(FASE, encoding="utf-8")
    assert treinar_fase.ler_ambiente(tmp_path)["decidir_no_surgimento"] is False


# --- Modo da rede ------------------------------------------------------------------------------

def test_modo_da_rede_pelo_arquivo_e_pelo_state_dict(redes):
    antiga, nova = redes
    assert modo_da_rede(antiga) is False and modo_da_rede(str(nova)) is True
    dados = torch.load(nova, map_location="cpu", weights_only=False)
    assert modo_da_rede(dados) is True and modo_da_rede(dados["rede"]) is True


def test_carregar_rede_dos_dois_modos(redes):
    antiga, nova = redes
    assert carregar_rede(antiga, FASE).acoes_globais == 1
    assert carregar_rede(nova, FASE).acoes_globais == 2


def test_rede_de_uma_saida_com_o_modo_ligado_da_erro_claro(redes):
    antiga, nova = redes
    with pytest.raises(SystemExit, match="expandir_rede.py"):
        treinar_fase.verificar_rede_inicial(str(antiga), True)
    treinar_fase.verificar_rede_inicial(str(nova), True)  # não levanta
    treinar_fase.verificar_rede_inicial(str(antiga), False)
    treinar_fase.verificar_rede_inicial(str(nova), False)


def test_avaliar_gulosa_e_tempo_de_referencia_usam_o_modo(redes, monkeypatch):
    _, nova = redes
    vistos = []
    original = treinar_fase.AmbienteMonstervale

    def espiao(*args, **kwargs):
        vistos.append(kwargs.get("decidir_no_surgimento", False))
        return original(*args, **kwargs)

    monkeypatch.setattr(treinar_fase, "AmbienteMonstervale", espiao)
    rede = carregar_rede(nova, FASE)
    r = treinar_fase.avaliar_gulosa(rede, 0, FASE, decidir_no_surgimento=True)
    assert "minutos" in r and vistos == [True]
    assert treinar_fase.medir_tempo_referencia(str(nova), FASE, True) > 0
    assert vistos == [True, True]


# --- chamadas_no_meio --------------------------------------------------------------------------

def chamar_sempre_que_puder(env, rng):
    mascara = env.action_masks()
    return ACAO_CHAMAR if mascara[ACAO_CHAMAR] else ACAO_ESPERAR


def test_jogar_conta_as_chamadas_no_meio_da_onda():
    env = ambiente(FASE, decidir_no_surgimento=True)
    r = jogar(env, chamar_sempre_que_puder, 0)
    chamadas = sum(1 for _, a in env.historico if a == ACAO_CHAMAR)
    assert r["chamadas_no_meio"] > 0
    assert r["chamadas_no_meio"] < chamadas  # a primeira chamada de cada onda "normal" não conta
    # modo antigo: nunca há meio de onda
    assert jogar(ambiente(FASE), lambda e, rng: ACAO_CHAMAR, 0)["chamadas_no_meio"] == 0


def test_resumir_tira_a_media_e_json_antigo_vira_traco():
    base = {"estado": "won", "estrelas": 3, "vidas": 20, "onda": 5, "retorno": 1.0, "quadro": 600, "ouro": 10}
    r = resumir(FASE, "x", [{**base, "chamadas_no_meio": 2}, {**base, "chamadas_no_meio": 4}])
    assert r.chamadas_no_meio == 3.0 and "| 3.0 |" in r.linha()
    sem = resumir(FASE, "x", [base])
    assert sem.chamadas_no_meio is None and sem.linha().rstrip().endswith("| — |")
    assert "Chamadas no meio da onda" in CABECALHO
    assert sem.linha().count("|") == CABECALHO.splitlines()[0].count("|")
    antigo = {k: v for k, v in sem.__dict__.items() if k != "chamadas_no_meio"}
    assert Resultado(**antigo).chamadas_no_meio is None


# --- Avaliação dos dois modos ------------------------------------------------------------------

@pytest.mark.parametrize("indice,modo", [(0, False), (1, True)])
def test_avaliar_rede_funciona_nos_dois_modos(redes, tmp_path, monkeypatch, indice, modo):
    monkeypatch.setattr(agente_rede, "SEMENTES_SORTEADA", [0, 1])
    monkeypatch.setattr(agente_rede, "PERTURBACOES", [0])
    caminho = redes[indice]
    saida = tmp_path / "saida"
    dados = avaliar_agente.avaliar_rede(caminho, FASE, 1, saida)
    assert dados["modo_decidir_no_surgimento"] is modo
    for chave in ("gulosa", "sorteada", "gulosa_perturbada"):
        assert "chamadas_no_meio" in dados[chave]
    assert dados["gulosa"]["chamadas_no_meio"] >= 0
    if not modo:
        assert dados["sorteada"]["chamadas_no_meio"] == 0.0
    texto = (saida / "avaliacao.md").read_text(encoding="utf-8")
    assert "Chamadas no meio da onda" in texto
    assert (saida / "partida_gulosa.json").exists()
    assert ("decidir no surgimento" in texto) is modo


def test_etapa_c_mostra_chamadas_no_meio_e_traco_na_referencia_antiga(redes, tmp_path, monkeypatch):
    monkeypatch.setattr(agente_rede, "SEMENTES_SORTEADA", [0])
    monkeypatch.setattr(agente_rede, "PERTURBACOES", [0])
    antiga, nova = redes
    ref = avaliar_agente.avaliar_rede(antiga, FASE, 1, tmp_path / "ref")
    for chave in ("gulosa", "sorteada"):  # simula um avaliacao.json de antes da C2
        ref[chave].pop("chamadas_no_meio")
    (tmp_path / "ref" / "avaliacao.json").write_text(json.dumps(ref), encoding="utf-8")
    avaliar_agente.avaliar_rede(nova, FASE, 1, tmp_path / "nova", tmp_path / "ref" / "avaliacao.json")
    texto = (tmp_path / "nova" / "avaliacao.md").read_text(encoding="utf-8")
    secao = texto.split("## Etapa C")[1]
    assert "Chamadas no meio da onda" in secao
    assert "| gulosa, referência |" in secao and secao.count("| — |") >= 2


# --- Partida exportada com sobreposição --------------------------------------------------------

def test_partida_exportada_tem_ondas_sobrepostas(redes, tmp_path):
    _, nova = redes
    destino = exportar_partida_gulosa(nova, FASE, tmp_path / "p.json", agente=chamar_sempre_que_puder)
    ondas = json.loads(destino.read_text(encoding="utf-8"))["waves"]
    assert len(ondas) >= 2
    sobrepostas = [
        (a["number"], b["number"]) for a, b in zip(ondas, ondas[1:])
        if a["cleared_at"] is None or b["started_at"] < a["cleared_at"]
    ]
    assert sobrepostas, "chamar no meio da onda tem que gerar started_at < cleared_at da anterior"
    assert all(b["started_at"] >= a["started_at"] for a, b in zip(ondas, ondas[1:]))


def test_demonstracao_e_jogar_gulosa_usam_o_modo_da_rede(redes):
    from monstervale_ia.imitacao import demonstracao_da_rede, jogar_gulosa

    antiga, nova = redes
    formatos = {}
    for caminho, esperado in ((antiga, 1), (nova, 2)):
        rede = carregar_rede(caminho, FASE)
        demo = demonstracao_da_rede(rede, FASE)
        assert demo.mascaras.shape[1] == 1980 + esperado
        formatos[esperado] = demo.globais.shape[1]
        assert jogar_gulosa(rede, FASE)["estado"] in ("won", "lost", "playing")
    assert formatos[2] == formatos[1] + 3
