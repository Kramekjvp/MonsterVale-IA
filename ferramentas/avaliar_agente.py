"""Avalia uma rede treinada pelo critério da decisão 12 (fase dominada?).

Grava, na pasta de saída (padrão: ao lado da rede): avaliacao.md, avaliacao.json
e partida_gulosa.json (a partida da gulosa no formato do jogo, para o M7).

Uso:
  uv run python ferramentas/avaliar_agente.py resultados/treinos/x/rede.pt --fase level_01 --processos 8

--referencia CAMINHO (um avaliacao.json anterior) acrescenta a seção da etapa C: comparação com a
rede de referência, portão e meta C1 (também gravados em avaliacao.json, chave "etapa_c").
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from monstervale_ia.agente_rede import (
    comparar_com_humano, criterio_dominada, exportar_partida_gulosa, modo_da_rede, por_ouro_da_rede, pontos_da_rede,
    robustez_gulosa,
)
from monstervale_ia.agentes import heuristico
from monstervale_ia.dados_jogo import carregar_fase
from monstervale_ia.avaliacao import (
    CABECALHO, PADRAO_PONTOS, Resultado, adicionar_flags_pontos, avaliar, pontos_dos_argumentos, veredito_etapa_c,
)


def _linha_comparacao(rotulo: str, r: dict) -> str:
    """Uma linha da tabela da etapa C; campos ausentes (avaliacao.json antigo) viram '—'."""
    def pct(chave):
        return f"{r[chave]:.0%}" if chave in r else "—"
    ouro = f"{r['ouro_medio']:.0f}" if "ouro_medio" in r else "—"
    meio = r.get("chamadas_no_meio")
    meio = "—" if meio is None else f"{meio:.1f}"
    return (
        f"| {rotulo} | {r['vitorias']:.0%} | {r['tres_estrelas']:.0%} | {r['vidas_media']:.1f} | "
        f"{pct('perfeitas')} | {r['minutos_medio']:.2f} | {ouro} | {meio} |"
    )


def secao_etapa_c(referencia: dict, gulosa: Resultado, sorteada: Resultado, veredito: dict) -> list[str]:
    cab = [
        "| | Vitórias | 3★ | Vidas | Sem perder vidas | Minutos | Ouro sobrando | Chamadas no meio da onda |",
        "|---|---|---|---|---|---|---|---|",
    ]
    rg, rs = referencia["gulosa"], referencia["sorteada"]
    g, s = asdict(gulosa), asdict(sorteada)
    var_s = (s["minutos_medio"] / rs["minutos_medio"] - 1) * 100 if rs["minutos_medio"] else 0.0
    return [
        "", "## Etapa C: comparação com a referência", "",
        f"Referência: `{referencia.get('rede', '?')}`", "",
        *cab,
        _linha_comparacao("gulosa, referência", rg), _linha_comparacao("gulosa, nova", g),
        _linha_comparacao("sorteada, referência", rs), _linha_comparacao("sorteada, nova", s),
        "",
        f"Variação do tempo: gulosa {veredito['variacao_minutos_pct']:+.1f}%, sorteada {var_s:+.1f}%.",
        "",
        f"**Portão: {'PASSA' if veredito['portao'] else 'FALHA'}** — gulosa "
        f"{'ok' if veredito['gulosa_ok'] else 'não ok'} (vence com 3★ e vidas >= referência); sorteada "
        f"{'ok' if veredito['sorteada_ok'] else 'não ok'} (3★ >= {veredito['minimo_tres_estrelas_sorteada']:.0%}, "
        "vitórias >= referência − 1 pp).",
        f"**Meta C1: {'CUMPRIDA' if veredito['meta_c1'] else 'não cumprida'}** — gulosa em "
        f"{100 + veredito['variacao_minutos_pct']:.1f}% do tempo da referência (meta: <= 90% e portão).",
    ]


def avaliar_rede(
    caminho: Path, fase: str, processos: int, saida: Path, referencia: Path | None = None,
    decidir_por_ouro: bool | None = None, pontos: dict | None = None,
) -> dict:
    saida.mkdir(parents=True, exist_ok=True)
    por_ouro = por_ouro_da_rede(caminho, decidir_por_ouro)
    pontos_usados = pontos_da_rede(caminho, pontos) if por_ouro else {}  # resolvidos UMA vez
    # Completos (as 3 chaves): resolver de novo dentro das funções dá o mesmo, mesmo quando a flag = padrão.
    pontos_completos = {**PADRAO_PONTOS, **pontos_usados} if por_ouro else None
    gulosa, sorteada, veredito = criterio_dominada(
        caminho, fase, processos, decidir_por_ouro=decidir_por_ouro, pontos=pontos_completos)
    perturbada = robustez_gulosa(caminho, fase, processos, decidir_por_ouro=decidir_por_ouro, pontos=pontos_completos)
    heur = avaliar(fase, "heurístico", heuristico, [0])
    comparacao = comparar_com_humano(gulosa, fase)
    modo = modo_da_rede(caminho)
    partida = exportar_partida_gulosa(
        caminho, fase, saida / "partida_gulosa.json", decidir_por_ouro=por_ouro, pontos_resolvidos=pontos_usados)

    linhas = [
        f"# Avaliação de {caminho.name} em {fase}",
        "",
        f"Modo da rede: {('decidir por ouro (C3)' if por_ouro else 'decidir no surgimento (C2)') if modo else 'antigo (decide só com o campo limpo)'}.",
        "",
        f"**Veredito (decisão 12): {'FASE DOMINADA' if veredito.dominada else 'fase NÃO dominada'}**"
        f" — gulosa {'vence com 3★' if veredito.gulosa_venceu_3_estrelas else 'não vence com 3★'};"
        f" sorteada tira 3★ em {veredito.tres_estrelas_sorteada:.0%} de {sorteada.partidas} partidas"
        f" (mínimo {veredito.minimo:.0%}).",
        "",
        CABECALHO,
        gulosa.linha(), sorteada.linha(), perturbada.linha(), heur.linha(),
    ]
    if comparacao:
        h, a = comparacao["humano"], comparacao["agente"]
        linhas.append(
            f"| **melhor humano** | 1 | 100% | {'100%' if h['estrelas'] == 3 else '0%'} | "
            f"{'100%' if h['vidas'] >= carregar_fase(fase)['lives'] else '0%'} | {h['estrelas']} | "
            f"{h['vidas']} | todas | — | {h['minutos']:.1f} | {h['ouro_final']} | — |"
        )
        linhas += [
            "", "## Comparação com o melhor humano", "",
            "| | Vidas | Ouro sobrando | Minutos |", "|---|---|---|---|",
            f"| rede gulosa | {a['vidas']:.0f} | {a['ouro_final']:.0f} | {a['minutos']:.1f} |",
            f"| melhor humano | {h['vidas']} | {h['ouro_final']} | {h['minutos']:.1f} |",
        ]
    etapa_c = None
    if referencia is not None:
        ref = json.loads(referencia.read_text(encoding="utf-8"))
        etapa_c = veredito_etapa_c(ref["gulosa"], ref["sorteada"], asdict(gulosa), asdict(sorteada))
        etapa_c["referencia"] = str(referencia)
        linhas += secao_etapa_c(ref, gulosa, sorteada, etapa_c)
    linhas += ["", f"Partida gulosa exportada: `{partida.name}`."]
    (saida / "avaliacao.md").write_text("\n".join(linhas) + "\n", encoding="utf-8")
    dados = {
        "rede": str(caminho), "fase": fase, "veredito": asdict(veredito),
        "gulosa": asdict(gulosa), "sorteada": asdict(sorteada), "gulosa_perturbada": asdict(perturbada),
        "heuristico": asdict(heur), "comparacao_humano": comparacao, "modo_decidir_no_surgimento": modo,
        "modo_decidir_por_ouro": por_ouro,
        "pontos_ouro": pontos_usados,
    }
    if etapa_c is not None:
        dados["etapa_c"] = etapa_c
    (saida / "avaliacao.json").write_text(json.dumps(dados, indent=2, ensure_ascii=False), encoding="utf-8")
    return dados


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("rede", type=Path)
    parser.add_argument("--fase", default="level_01")
    parser.add_argument("--processos", type=int, default=2)
    parser.add_argument("--saida", type=Path, default=None)
    parser.add_argument("--referencia", type=Path, default=None, help="avaliacao.json anterior (etapa C)")
    parser.add_argument("--decidir-por-ouro", action="store_true", default=None,
                        help="força o modo C3 (senão vem da config do .pt ou do ambiente.json ao lado dele)")
    adicionar_flags_pontos(parser)
    args = parser.parse_args()
    saida = args.saida or args.rede.parent
    avaliar_rede(args.rede, args.fase, args.processos, saida, args.referencia, args.decidir_por_ouro,
                 pontos_dos_argumentos(args))
    print((saida / "avaliacao.md").read_text(encoding="utf-8"))
