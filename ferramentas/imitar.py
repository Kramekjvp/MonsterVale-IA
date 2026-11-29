"""Pré-treina a rede imitando as partidas humanas da fase (clonagem de comportamento).

As partidas humanas são repetidas no ambiente; só as repetições que vencem com pelo menos
`--estrelas-minimas` estrelas viram demonstração. A rede aprende a prever a ação do humano (entropia
cruzada sobre os logits mascarados, como no PPO). Salva `rede_imitada.pt` no formato que o
`--partir-de` de treinar_fase.py aceita, e `imitacao.json` com as demos usadas, o resultado da
repetição de TODAS as partidas e o histórico de treino.

Padrões: 3 estrelas mínimas (as demos de 1★ contradizem a de 3★ nos primeiros passos); 300 épocas de Adam (taxa 1e-3, minilotes de 64), parando antes se a acurácia chegar a 100%;
`--coef-valor 0` (só a política). Com demos que se contradizem (mesmo estado, ações humanas
diferentes) a acurácia não chega a 100% e o treino roda as épocas todas.

Uso:
  uv run python ferramentas/imitar.py --fase level_02 --partir-de resultados/m6/level_01_rede_1M.pt \\
      --nome f2_imitacao --estrelas-minimas 3
  uv run python ferramentas/treinar_fase.py --fase level_02 --nome f2_pos --partir-de resultados/treinos/f2_imitacao/rede_imitada.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent


def principal() -> None:
    import torch

    from monstervale_ia import imitacao as im
    from monstervale_ia.agente_rede import carregar_rede
    from monstervale_ia.ambiente import TIPOS_POR_CELULA, AmbienteMonstervale
    from monstervale_ia.ppo import criar_rede

    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser()
    parser.add_argument("--fase", default="level_02")
    parser.add_argument("--partir-de", default=None, help="rede.pt de onde começar (senão, rede nova)")
    parser.add_argument("--nome", required=True, help="pasta em resultados/treinos/")
    parser.add_argument("--estrelas-minimas", type=int, default=3)
    parser.add_argument("--epocas", type=int, default=300)
    parser.add_argument("--taxa", type=float, default=1e-3)
    parser.add_argument("--coef-valor", type=float, default=0.0)
    parser.add_argument("--gamma", type=float, default=0.999)
    parser.add_argument("--semente", type=int, default=1)
    parser.add_argument("--dispositivo", default="cpu")
    parser.add_argument("--pasta-partidas", default=str(im.PASTA_PARTIDAS),
                        help="pasta com as partidas partida_*_<fase>.json (padrão: as do jogo)")
    args = parser.parse_args()

    pasta = RAIZ / "resultados" / "treinos" / args.nome
    pasta.mkdir(parents=True, exist_ok=True)

    reps = im.repeticoes(args.fase, args.pasta_partidas)
    demos = im.aceitas(reps, args.estrelas_minimas)
    print(f"partidas humanas repetidas no ambiente ({args.fase}):")
    for d in reps:
        usada = "USADA " if d in demos else "ignorada"
        print(f"  {usada} {d.arquivo}: humano {d.resultado_humano} {d.estrelas_humano}★ → ambiente {d.estado}"
              f" {d.estrelas}★, {d.vidas} vidas, {d.feitas} ações feitas, {d.invalidas} inválidas")
    if not demos:
        sys.exit("nenhuma repetição venceu com as estrelas pedidas: nada para imitar")
    print(f"{len(demos)} demonstrações, {sum(len(d) for d in demos)} passos")

    torch.manual_seed(args.semente)  # antes de criar a rede: sem --partir-de a inicialização é determinística
    if args.partir_de:
        dados = torch.load(args.partir_de, map_location="cpu", weights_only=False)
        config = dados["config"]
        rede = carregar_rede(args.partir_de, args.fase)
    else:
        config = {"rede": {}}
        rede = criar_rede(AmbienteMonstervale(args.fase), TIPOS_POR_CELULA)

    historico = im.treinar_imitacao(
        rede, demos, epocas=args.epocas, taxa=args.taxa, coef_valor=args.coef_valor, gamma=args.gamma,
        semente=args.semente, dispositivo=args.dispositivo, parar_em_acuracia=1.0,
    )
    final = historico[-1]
    print(f"épocas: {final['epoca']}/{args.epocas}  perda final {final['perda']:.4f}"
          f"  acurácia final {final['acuracia']:.4f}")

    rede.cpu()
    torch.save({"rede": rede.state_dict(), "config": config}, pasta / "rede_imitada.pt")
    gulosa = im.jogar_gulosa(rede, args.fase)
    (pasta / "imitacao.json").write_text(json.dumps({
        "fase": args.fase, "estrelas_minimas": args.estrelas_minimas, "partir_de": args.partir_de,
        "epocas": args.epocas, "taxa": args.taxa, "coef_valor": args.coef_valor, "gamma": args.gamma,
        "semente": args.semente,
        **({"pasta_partidas": args.pasta_partidas} if Path(args.pasta_partidas) != im.PASTA_PARTIDAS else {}),
        "repeticoes": [d.resumo() | {"usada": d in demos} for d in reps],
        "demos_usadas": [d.arquivo for d in demos],
        "historico": historico, "acuracia_final": final["acuracia"], "gulosa": gulosa,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"partida gulosa da rede imitada: {gulosa['estado']} {gulosa['estrelas']}★, {gulosa['vidas']} vidas,"
          f" onda {gulosa['onda']}")
    print(f"  posicionou: {gulosa['posicionou']}  melhorou {gulosa['melhorar']}  dispensou {gulosa['dispensar']}"
          f"  ondas chamadas {gulosa['chamar_onda']}")
    print(f"→ {pasta / 'rede_imitada.pt'}")


if __name__ == "__main__":
    principal()
