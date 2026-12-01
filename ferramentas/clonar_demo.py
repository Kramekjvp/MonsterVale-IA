"""Clona (imitação) uma demonstração humana sobre uma rede C2/C3 e imprime a partida gulosa no modo certo.

Uso:
  uv run python ferramentas/clonar_demo.py ORIGEM.pt --demos DEMOS.pt --fase level_02 --saida NOVA.pt
      [--epocas 500] [--coef-valor 0.5] [--decidir-por-ouro]

ORIGEM.pt é o arquivo de um treino (``{"rede", "config"}``) de uma rede do modo C2 (1982 ações). DEMOS.pt vem de
``demo_humana_c2.py`` (``--modo c3`` para o modo por ouro). A clonagem para na 1ª época com 100% de acurácia.
A nova rede é salva com ``decidir_por_ouro`` na config; ``agente_rede.por_ouro_da_rede`` lê de lá.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from monstervale_ia.agente_rede import carregar_rede
from monstervale_ia.imitacao import acuracia, carregar_demos, jogar_gulosa, treinar_imitacao


def clonar(
    origem: Path, demos: Path, fase: str, saida: Path, epocas: int = 500, coef_valor: float = 0.5,
    decidir_por_ouro: bool = False,
) -> dict:
    """Faz a clonagem e salva a rede. Devolve {"acuracia_antes", "historico", "gulosa"}."""
    salvo = torch.load(origem, map_location="cpu", weights_only=False)
    rede = carregar_rede(origem, fase)
    if rede.acoes_globais != 2:
        raise SystemExit(f"erro: {origem} não é uma rede do modo C2 (1982 ações); expanda-a antes (expandir_rede.py)")
    lista = carregar_demos(demos)
    antes = acuracia(rede, lista)
    historico = treinar_imitacao(rede, lista, epocas=epocas, coef_valor=coef_valor, parar_em_acuracia=1.0)
    gulosa = jogar_gulosa(rede, fase, decidir_por_ouro=decidir_por_ouro)
    config = dict(salvo.get("config", {}))
    config["decidir_por_ouro"] = bool(decidir_por_ouro)
    saida.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"rede": rede.state_dict(), "config": config}, saida)
    return {"acuracia_antes": antes, "historico": historico, "gulosa": gulosa}


def principal() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("origem", type=Path)
    parser.add_argument("--demos", type=Path, required=True)
    parser.add_argument("--fase", required=True)
    parser.add_argument("--saida", type=Path, required=True)
    parser.add_argument("--epocas", type=int, default=500)
    parser.add_argument("--coef-valor", type=float, default=0.5)
    parser.add_argument("--decidir-por-ouro", action="store_true", help="joga a gulosa no modo C3 e grava isso na config")
    args = parser.parse_args()
    r = clonar(args.origem, args.demos, args.fase, args.saida, args.epocas, args.coef_valor, args.decidir_por_ouro)
    print("acurácia antes", r["acuracia_antes"])
    print("épocas", r["historico"][-1])
    print("gulosa", r["gulosa"])
    print(f"rede salva em {args.saida}")


if __name__ == "__main__":
    principal()
