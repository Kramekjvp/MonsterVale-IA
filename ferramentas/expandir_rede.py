"""Expande uma rede treinada para um ambiente com mais globais e a ação "esperar" (etapa C2).

A rede nova joga igual à antiga nas situações antigas: as colunas dos globais novos
são zero, e a linha de "esperar" é cópia da de "chamar" com uma margem somada ao viés
(nota de esperar = nota de chamar + margem, em qualquer estado).

Uso:
  uv run python ferramentas/expandir_rede.py ANTIGA.pt --globais-novos 3 --acoes-globais 2 \\
      --saida NOVA.pt [--margem-esperar 5]
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import torch

from monstervale_ia.rede import RedePolitica, deduzir_formato, expandir_pesos


def expandir_arquivo(
    antiga: str | Path, saida: str | Path, globais_novos: int, acoes_globais: int, margem_esperar: float = 5.0
) -> dict:
    """Lê ``antiga`` ({"rede", "config"}), grava ``saida`` no mesmo formato e devolve o conteúdo."""
    salvo = torch.load(antiga, map_location="cpu", weights_only=False)
    formato = deduzir_formato(salvo["rede"])
    if acoes_globais < formato["acoes_globais"]:
        raise ValueError(f"--acoes-globais {acoes_globais} é menor que as {formato['acoes_globais']} da rede antiga")
    formato["tamanho_global"] += globais_novos
    formato["acoes_globais"] = acoes_globais
    rede_nova = RedePolitica(**formato)
    rede_nova.load_state_dict(expandir_pesos(salvo["rede"], rede_nova, margem_esperar))

    config = copy.deepcopy(salvo.get("config", {}))
    # o que o ConfigPPO.rede precisa para recriar a rede (criar_rede deduz o resto do ambiente)
    config["rede"] = {**config.get("rede", {}), "acoes_globais": acoes_globais}
    config["expandida_de"] = str(antiga)
    novo = {"rede": rede_nova.state_dict(), "config": config}
    Path(saida).parent.mkdir(parents=True, exist_ok=True)
    torch.save(novo, saida)
    return novo


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("antiga", help="rede .pt de partida")
    p.add_argument("--globais-novos", type=int, required=True, help="quantos números novos no fim do vetor global")
    p.add_argument("--acoes-globais", type=int, default=2, help="saídas não espaciais (2 = chamar e esperar)")
    p.add_argument("--margem-esperar", type=float, default=5.0, help="quanto esperar vence chamar")
    p.add_argument("--saida", required=True)
    a = p.parse_args()
    expandir_arquivo(a.antiga, a.saida, a.globais_novos, a.acoes_globais, a.margem_esperar)
    print(f"rede expandida gravada em {a.saida}")


if __name__ == "__main__":
    main()
