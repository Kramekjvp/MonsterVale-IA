"""Etapa D, prioridade de ataque (lento): o Godot repete o roteiro de um plano com prioridade e dá o mesmo estado.

O recorded_player do jogo não repete a ação de prioridade, então o plano vira um roteiro de quadros absolutos
(``busca.exportar`` grava ``melhor_roteiro.json``) e ``ferramentas/executar_roteiro.gd`` o repete no Godot de
verdade. As impressões do estado (SHA-1 de tudo, de 30 em 30 quadros e no último) têm que ser iguais às do Python.
"""

import json
import os
import subprocess
import warnings
from pathlib import Path

import numpy as np
import pytest

from monstervale_ia.busca import PARAMETROS_PADRAO, exportar, repetir_plano
from monstervale_ia.dados_jogo import carregar_catalogo, carregar_fase
from monstervale_ia.plano import Contexto, compor, decompor, mutar
from monstervale_ia.roteiro import executar
from monstervale_ia.simulacao import Simulacao

RAIZ = Path(__file__).resolve().parent.parent
GODOT = Path(os.environ.get("MONSTERVALE_GODOT", "D:/Ferramentas/Godot/Godot_v4.7.2-stable_win64_console.exe"))
GULOSA = RAIZ / "resultados" / "c2" / "level_01_partida_gulosa.json"
FASE = "level_01"

pytestmark = [
    pytest.mark.lento,
    pytest.mark.skipif(not GODOT.exists(), reason=f"Godot não encontrado em {GODOT}"),
    pytest.mark.skipif(not GULOSA.exists(), reason="partida gulosa da F1 (C2) não está no repositório"),
]


def _plano_com_prioridade() -> dict:
    ctx = Contexto.de_fase(FASE)
    semente = json.loads(GULOSA.read_text(encoding="utf-8"))
    rng = np.random.default_rng(5)
    plano = compor(FASE, *decompor(semente, ctx), ctx)
    for _ in range(40):
        plano = mutar(plano, rng, ctx, nome="trocar_prioridade")
    return plano


def test_godot_repete_o_roteiro_do_plano_com_prioridade(tmp_path):
    plano = _plano_com_prioridade()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, resultado = exportar(FASE, plano, PARAMETROS_PADRAO, tmp_path / "busca")
    arquivo = tmp_path / "busca" / "melhor_roteiro.json"
    assert arquivo.exists()
    roteiro = json.loads(arquivo.read_text(encoding="utf-8"))["melhor_roteiro"]
    assert sum(a[1] == "priority" for a in roteiro["actions"]) > 10
    jogo = RAIZ / "jogo"
    try:
        relativo = lambda p: os.path.relpath(p, jogo).replace("\\", "/")  # noqa: E731
        args = [str(GODOT), "--headless", "--path", ".", "-s", "../ferramentas/executar_roteiro.gd", "--",
                relativo(arquivo), relativo(tmp_path / "saida.json")]
    except ValueError:
        pytest.skip("pasta temporária em outro disco: o script do Godot só aceita caminhos relativos a jogo/")
    subprocess.run(args, cwd=jogo, check=True, capture_output=True, timeout=1800)
    godot = json.loads((tmp_path / "saida.json").read_text(encoding="utf-8"))["melhor_roteiro"]

    catalogo = carregar_catalogo()
    sim = Simulacao(catalogo, carregar_fase(FASE))
    sim.registrar_eventos = False
    python = executar(sim, roteiro["actions"], sorted(catalogo["monsters"]), roteiro["frames"])
    assert all(godot["results"]) and all(python["results"])  # nenhum clique falhou
    assert godot["state"] == python["state"] == resultado.estado == "won"
    assert godot["prints"] == python["prints"]  # estado idêntico quadro a quadro
    assert godot["prints"][-1][2] == resultado.vidas and godot["prints"][-1][1] == resultado.ouro
    # a repetição por plano (ambiente) e o roteiro dão a mesma partida
    assert repetir_plano(FASE, plano).resultado == repetir_plano(FASE, plano, gravar_roteiro=True).resultado
