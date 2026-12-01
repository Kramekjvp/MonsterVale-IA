"""Partidas C2 e C3 (chamadas sobrepostas, construção no meio da onda) repetidas no Godot de verdade.

Lento: gera partidas no ambiente (``salvar_relatorio`` com o ajuste de tempos), repete com o jogador gravado
do jogo (``ferramentas/capturar_partidas.gd``) e compara com o ambiente o estado final, as ações por quadro e
as impressões digitais quadro a quadro. Pulado se o Godot não existir (ou ``MONSTERVALE_GODOT`` aponta nada).
"""

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from monstervale_ia.agentes import heuristico
from monstervale_ia.ambiente import ACAO_CHAMAR, ACAO_ESPERAR, AmbienteMonstervale
from monstervale_ia.dados_jogo import carregar_catalogo, carregar_fase
from monstervale_ia.roteiro import executar
from monstervale_ia.simulacao import Simulacao

RAIZ = Path(__file__).resolve().parent.parent
GODOT = Path(os.environ.get("MONSTERVALE_GODOT", "D:/Ferramentas/Godot/Godot_v4.7.2-stable_win64_console.exe"))
# (fase, semente, chance de chamar com monstros em campo): sobreposição, inclusive em cadeia
CASOS = [("level_01", 0, 0.0), ("level_01", 1, 0.5), ("level_03", 0, 0.2), ("level_05", 2, 0.3)]
GULOSA_F1 = RAIZ / "resultados" / "c2" / "partidas" / "partida_rede_c2_level_01.json"

pytestmark = [
    pytest.mark.lento,
    pytest.mark.skipif(not GODOT.exists(), reason=f"Godot não encontrado em {GODOT}"),
]


def _gerar(modo: str, pasta: Path) -> dict:
    historicos = {}
    for fase, semente, chance_meio in CASOS:
        opcoes = {"decidir_por_ouro": True, "intervalo_min_ouro": 60} if modo == "c3" else {}
        env = AmbienteMonstervale(fase, gravar=True, decidir_no_surgimento=True, **opcoes)
        env.reset(seed=semente)
        rng = np.random.default_rng(semente)
        heur = heuristico(None)
        acoes_no_meio = chamadas_no_meio = 0
        while True:
            a = heur(env, rng)
            if not env.action_masks()[a]:
                a = ACAO_ESPERAR if env._meio_de_onda else ACAO_CHAMAR
            if a == ACAO_CHAMAR and env._meio_de_onda and rng.random() >= chance_meio:
                a = ACAO_ESPERAR
            if env._meio_de_onda and a == ACAO_CHAMAR:
                chamadas_no_meio += 1
            if env._meio_de_onda and a not in (ACAO_CHAMAR, ACAO_ESPERAR):
                acoes_no_meio += 1
            _, _, terminou, truncou, _ = env.step(a)
            if terminou or truncou:
                break
        nome = f"{modo}_{fase}_s{semente}.json"
        env.salvar_relatorio(pasta / "partidas" / nome)
        historicos[nome] = {
            "level": fase, "roteiro": env.historico_como_roteiro(), "estado": env.sim.estado,
            "vidas": env.sim.vidas, "ouro": env.sim.ouro, "quadro": env.quadro,
            "acoes_no_meio": acoes_no_meio, "chamadas_no_meio": chamadas_no_meio,
        }
    return historicos


def _capturar(pasta_partidas: Path, saida: Path) -> dict:
    jogo = RAIZ / "jogo"
    try:
        relativo = lambda p: os.path.relpath(p, jogo).replace("\\", "/")  # noqa: E731
        args = [str(GODOT), "--headless", "--path", ".", "-s", "../ferramentas/capturar_partidas.gd", "--",
                relativo(saida), relativo(pasta_partidas)]
    except ValueError:
        pytest.skip("pasta temporária em outro disco: o script do Godot só aceita caminhos relativos a jogo/")
    subprocess.run(args, cwd=jogo, check=True, capture_output=True, timeout=1800)
    return json.loads(saida.read_text(encoding="utf-8"))


@pytest.fixture(scope="module", params=["c2", "c3"])
def repeticao(request, tmp_path_factory):
    pasta = tmp_path_factory.mktemp(f"godot_{request.param}")
    historicos = _gerar(request.param, pasta)
    capturas = _capturar(pasta / "partidas", pasta / "captura.json")
    return request.param, historicos, capturas


def test_ha_sobreposicao_e_acoes_no_meio_da_onda(repeticao):
    modo, historicos, _ = repeticao
    assert sum(h["chamadas_no_meio"] for h in historicos.values()) >= 5
    if modo == "c3":
        assert sum(h["acoes_no_meio"] for h in historicos.values()) >= 10


@pytest.mark.parametrize("indice", range(len(CASOS)))
def test_repete_igual_no_godot(repeticao, indice):
    modo, historicos, capturas = repeticao
    fase, semente, _ = CASOS[indice]
    nome = f"{modo}_{fase}_s{semente}.json"
    nosso, jogo = historicos[nome], capturas[nome]
    assert not jogo["failed_clicks"]
    assert (jogo["state"], jogo["lives"], jogo["gold"], jogo["frames"]) == (
        nosso["estado"], nosso["vidas"], nosso["ouro"], nosso["quadro"])
    # ações por quadro (tipo, quadro): a primeira divergência aparece aqui
    assert [a[:2] for a in jogo["actions"]] == [a[:2] for a in nosso["roteiro"]]
    # estado quadro a quadro: o roteiro do ambiente rodado no Python tem que dar as impressões do Godot
    catalogo = carregar_catalogo()
    sim = Simulacao(catalogo, carregar_fase(fase))
    sim.registrar_eventos = False
    obtido = executar(sim, nosso["roteiro"], sorted(catalogo["monsters"]), jogo["frames"])
    assert all(obtido["results"])
    assert obtido["prints"] == jogo["prints"]


@pytest.mark.skipif(not GULOSA_F1.exists(), reason="partida gulosa da F1 (C2) não está no repositório")
def test_gulosa_da_f1_continua_repetindo(tmp_path):
    (tmp_path / "partidas").mkdir()
    (tmp_path / "partidas" / GULOSA_F1.name).write_text(GULOSA_F1.read_text(encoding="utf-8"), encoding="utf-8")
    captura = _capturar(tmp_path / "partidas", tmp_path / "captura.json")[GULOSA_F1.name]
    humano = json.loads(GULOSA_F1.read_text(encoding="utf-8"))
    assert captura["state"] == humano["result"] == "won"
    assert captura["lives"] == humano["lives_final"]
    assert not captura["failed_clicks"]
