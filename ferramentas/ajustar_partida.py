"""Ajusta uma partida humana para o ambiente por fase de construção.

O humano age no meio das ondas; o ambiente só constrói entre elas, então ações feitas no meio da onda w
só acontecem antes da onda w+1 (adiadas). Isso pode custar vidas/estrelas. A ferramenta procura, por busca
em feixe, o conjunto de ações a ANTECIPAR (`wave` -> `wave - 1`: feitas na construção anterior) que
maximiza (vitória, estrelas, vidas) da repetição no ambiente, e grava uma CÓPIA do JSON só com esses
campos `wave` alterados, mais o campo `"ajuste"` no topo. O arquivo mantém o nome `partida_*_<fase>.json`
para `demonstracoes(pasta=...)` achá-lo.

Uso:
  uv run python ferramentas/ajustar_partida.py --fase level_05 \\
      --arquivo jogo/tests/fixtures/partidas/partida_2026-11-07_12-12-05_level_05.json \\
      --saida dados/partidas_ajustadas/
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent


def principal() -> None:
    from monstervale_ia import imitacao as im

    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--fase", required=True)
    parser.add_argument("--arquivo", required=True, help="JSON da partida humana")
    parser.add_argument("--saida", required=True, help="pasta onde gravar a cópia ajustada")
    parser.add_argument("--largura", type=int, default=4, help="largura do feixe")
    parser.add_argument("--max-antecipadas", type=int, default=8)
    parser.add_argument("--tempo-limite", type=float, default=600.0, help="segundos")
    args = parser.parse_args()

    caminho = Path(args.arquivo)
    partida = json.loads(caminho.read_text(encoding="utf-8"))
    base = im.repetir_dados(args.fase, partida)
    print(f"sem ajuste: {base.estado} {base.estrelas}★, {base.vidas} vidas, {base.invalidas} inválidas"
          f" (humano {partida.get('stars')}★, {partida.get('lives_final')} vidas)")

    def aviso(conjunto, d):
        print(f"  melhor até agora: antecipar {list(conjunto)} → {d.estado} {d.estrelas}★, {d.vidas} vidas", flush=True)

    r = im.ajustar(args.fase, partida, largura=args.largura, max_antecipadas=args.max_antecipadas,
                   tempo_limite=args.tempo_limite, aviso=aviso)
    r["partida"]["ajuste"]["original"] = caminho.name
    saida = Path(args.saida)
    saida.mkdir(parents=True, exist_ok=True)
    destino = saida / caminho.name
    destino.write_text(json.dumps(r["partida"], indent=2, ensure_ascii=False), encoding="utf-8")
    rep = r["repeticao"]
    print(f"resultado: antecipar {r['antecipadas']} → {rep['estado']} {rep['estrelas']}★, {rep['vidas']} vidas,"
          f" {rep['feitas']} feitas, {rep['invalidas']} inválidas ({r['avaliacoes']} repetições, {r['segundos']:.0f} s)")
    print(f"→ {destino}")


if __name__ == "__main__":
    principal()
