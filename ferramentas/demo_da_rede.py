"""Grava a partida gulosa de uma rede como demonstração de imitação (etapa C).

A demonstração (arquivo de `imitacao.salvar_demos`) serve de `--demos` do treinar_fase.py: a rede nova
imita a melhor rede de antes enquanto aprende a ser mais rápida.

Uso:
  uv run python ferramentas/demo_da_rede.py resultados/treinos/f2/melhor_rede.pt --fase level_02 --saida resultados/demos_f2.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from monstervale_ia.agente_rede import carregar_rede
from monstervale_ia.imitacao import demonstracao_com_esperar, demonstracao_da_rede, salvar_demos


def principal() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("rede", help="rede.pt/melhor_rede.pt")
    parser.add_argument("--fase", required=True)
    parser.add_argument("--saida", required=True, help="arquivo .pt das demonstrações")
    parser.add_argument("--com-esperar", action="store_true",
                        help="rede antiga (modo antigo): grava a partida dela no modo decidir-no-surgimento, com ESPERAR no meio da onda")
    args = parser.parse_args()

    rede = carregar_rede(args.rede, args.fase)  # o modo (C2 ou antigo) vem da própria rede
    if args.com_esperar:
        demo = demonstracao_com_esperar(rede, args.fase, arquivo=args.rede)
    else:
        demo = demonstracao_da_rede(rede, args.fase, arquivo=args.rede)
    saida = Path(args.saida)
    saida.parent.mkdir(parents=True, exist_ok=True)
    salvar_demos([demo], saida)
    print(f"modo {'decidir no surgimento' if rede.acoes_globais == 2 or args.com_esperar else 'antigo'}: estado {demo.estado}, {demo.estrelas}★, {demo.vidas} vidas, {demo.quadros / 3600:.2f} min,"
          f" {len(demo)} passos → {saida}")


if __name__ == "__main__":
    principal()
