"""Etapa D (lento): o Godot repete o melhor plano de uma busca curta na F1 e dá o mesmo resultado."""

import json
import os
import subprocess
from pathlib import Path

import pytest

from monstervale_ia.busca import buscar

RAIZ = Path(__file__).resolve().parent.parent
GODOT = Path(os.environ.get("MONSTERVALE_GODOT", "D:/Ferramentas/Godot/Godot_v4.7.2-stable_win64_console.exe"))
GULOSA = RAIZ / "resultados" / "c2" / "level_01_partida_gulosa.json"

pytestmark = [
    pytest.mark.lento,
    pytest.mark.skipif(not GODOT.exists(), reason=f"Godot não encontrado em {GODOT}"),
    pytest.mark.skipif(not GULOSA.exists(), reason="partida gulosa da F1 (C2) não está no repositório"),
]


def test_godot_repete_o_melhor_plano_da_busca(tmp_path):
    semente = json.loads(GULOSA.read_text(encoding="utf-8"))
    r = buscar("level_01", [semente], tmp_path / "busca", minutos=10.0, processos=1, semente=3, max_avaliacoes=16, lote=4, prioridade=False,
               mostrar=lambda *_: None)
    assert r["estado"] == "won"
    partidas = tmp_path / "partidas"
    partidas.mkdir()
    (partidas / "melhor_plano.json").write_bytes((tmp_path / "busca" / "melhor_plano.json").read_bytes())
    jogo = RAIZ / "jogo"
    try:
        relativo = lambda p: os.path.relpath(p, jogo).replace("\\", "/")  # noqa: E731
        args = [str(GODOT), "--headless", "--path", ".", "-s", "../ferramentas/capturar_partidas.gd", "--",
                relativo(tmp_path / "captura.json"), relativo(partidas)]
    except ValueError:
        pytest.skip("pasta temporária em outro disco: o script do Godot só aceita caminhos relativos a jogo/")
    subprocess.run(args, cwd=jogo, check=True, capture_output=True, timeout=1800)
    captura = json.loads((tmp_path / "captura.json").read_text(encoding="utf-8"))["melhor_plano.json"]
    assert not captura["failed_clicks"]
    assert (captura["state"], captura["lives"], captura["gold"], captura["frames"]) == (
        "won", r["vidas"], r["ouro"], round(r["minutos_de_jogo"] * 3600))
