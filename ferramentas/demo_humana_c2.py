"""Gera demonstrações de imitação a partir de partidas humanas, no modo "decidir no surgimento" (C2) ou por ouro (C3, --modo c3).

Repete cada partida humana no ambiente de 1982 ações (ver imitacao.demonstracao_humana_c2) e grava um
arquivo de `imitacao.salvar_demos` que serve de `--demos` do treinar_fase.py.

Uso:
  uv run python ferramentas/demo_humana_c2.py level_01 jogo/tests/fixtures/partidas/partida_2026-11-06_13-21-26_level_01.json --saida demos.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from monstervale_ia.imitacao import demonstracao_humana_c2, demonstracao_humana_c3, salvar_demos


def principal() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("fase")
    parser.add_argument("arquivos", nargs="+", help="partidas humanas (.json do jogo)")
    parser.add_argument("--saida", required=True, help="arquivo .pt das demonstrações")
    parser.add_argument("--modo", choices=["c2", "c3"], default="c2",
                        help="c3: ações no instante relativo à própria onda (decidir_por_ouro)")
    args = parser.parse_args()
    repetir = demonstracao_humana_c3 if args.modo == "c3" else demonstracao_humana_c2

    demos = []
    for arquivo in args.arquivos:
        demo = repetir(args.fase, arquivo)
        demos.append(demo)
        print(f"{demo.arquivo}: estado {demo.estado}, {demo.estrelas}★, {demo.vidas} vidas, {demo.quadros / 3600:.2f} min,"
              f" {len(demo)} passos, feitas {demo.feitas}, pendentes {demo.invalidas}"
              f" (humano: {demo.resultado_humano}, {demo.estrelas_humano}★, {demo.vidas_humano} vidas)")
    saida = Path(args.saida)
    saida.parent.mkdir(parents=True, exist_ok=True)
    salvar_demos(demos, saida)
    print(f"{len(demos)} demonstrações → {saida}")


if __name__ == "__main__":
    principal()
