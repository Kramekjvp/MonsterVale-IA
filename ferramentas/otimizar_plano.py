"""Etapa D: busca direta no simulador. Acha o plano de partida mais rápido que vence com 3★ e o máximo de vidas.

Uso:
  uv run python ferramentas/otimizar_plano.py level_01 --sementes resultados/c2/level_01_partida_gulosa.json \\
      --minutos 20 --processos 4 --saida D:/monstervale_tmp/d_f1 [--semente 0]

As sementes são partidas no formato do jogo (a gulosa da rede, partidas humanas...). Saídas em SAIDA:
  melhor_plano.json        o plano no formato do Godot (repete com ferramentas/capturar_partidas.gd)
  melhor_roteiro.json      só se o melhor plano usa prioridade de ataque (o recorded_player não a repete):
                           roteiro de quadros absolutos para ferramentas/executar_roteiro.gd; nesse caso não há
                           melhor_plano.json nem melhor_demo.pt (a rede não tem a ação)
  melhor_plano_busca.json  o mesmo plano com os tempos reais (serve de semente para outra busca)
  melhor_demo.pt           a demonstração (``imitacao.salvar_demos``), para ferramentas/clonar_demo.py --decidir-por-ouro
  historico.csv            uma linha por melhora
  config.json              os parâmetros de pontos de decisão (a rede tem que jogar com os mesmos) e da busca
  resumo.json              resultado final e avaliações por minuto
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from monstervale_ia.busca import PARAMETROS_PADRAO, buscar


def principal() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("fase")
    parser.add_argument("--sementes", nargs="+", type=Path, required=True, help="partidas .json (formato do jogo)")
    parser.add_argument("--minutos", type=float, required=True, help="orçamento de tempo da busca")
    parser.add_argument("--processos", type=int, default=4)
    parser.add_argument("--saida", type=Path, required=True)
    parser.add_argument("--semente", type=int, default=0, help="semente do sorteio das mutações")
    parser.add_argument("--lote", type=int, default=None, help="vizinhos por rodada (padrão: 3 por processo)")
    parser.add_argument("--paciencia", type=int, default=20, help="rodadas sem melhora antes de reiniciar")
    parser.add_argument("--sem-prioridade", action="store_true",
                        help="não sorteia a mutação de prioridade de ataque (para comparar com e sem)")
    parser.add_argument("--ganho-ouro-parada", type=int, default=PARAMETROS_PADRAO["ganho_ouro_parada"])
    parser.add_argument("--max-pontos-ouro", type=int, default=PARAMETROS_PADRAO["max_pontos_ouro"])
    parser.add_argument("--intervalo-min-ouro", type=int, default=PARAMETROS_PADRAO["intervalo_min_ouro"])
    args = parser.parse_args()
    parametros = {"ganho_ouro_parada": args.ganho_ouro_parada, "max_pontos_ouro": args.max_pontos_ouro,
                  "intervalo_min_ouro": args.intervalo_min_ouro}
    sementes = [json.loads(c.read_text(encoding="utf-8")) for c in args.sementes]
    r = buscar(args.fase, sementes, args.saida, args.minutos, args.processos, args.semente, parametros,
               args.lote, args.paciencia, prioridade=not args.sem_prioridade)
    chaves = ("estado", "estrelas", "vidas", "minutos_de_jogo", "ouro", "avaliacoes", "rodadas", "segundos",
              "avaliacoes_por_minuto", "cliques_prioridade")
    print(json.dumps({k: r[k] for k in chaves}, indent=1))
    if r["cliques_prioridade"]:
        print(f"o melhor plano usa prioridade: {args.saida}/melhor_roteiro.json (executar_roteiro.gd); "
              "sem melhor_plano.json nem melhor_demo.pt")
    else:
        print(f"plano e demonstração em {args.saida}")


if __name__ == "__main__":
    principal()
