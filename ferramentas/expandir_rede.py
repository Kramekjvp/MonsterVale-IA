"""Expande uma rede treinada para um ambiente com mais globais e a ação "esperar" (etapa C2).

A rede nova joga igual à antiga nas situações antigas: as colunas dos globais novos
são zero, e a linha de "esperar" é cópia da de "chamar" com uma margem somada ao viés
(nota de esperar = nota de chamar + margem, em qualquer estado).

Uso:
  uv run python ferramentas/expandir_rede.py ANTIGA.pt --globais-novos 3 --acoes-globais 2 \\
      --saida NOVA.pt [--margem-esperar 5] [--imitar-fase level_02 [--epocas 300] [--coef-valor 0]]

Com --imitar-fase, depois de expandir a rede nova imita a gulosa da rede ANTIGA (jogada no modo
antigo e repetida no modo novo com ESPERAR no meio da onda: imitacao.demonstracao_com_esperar) até
acertar 100% das ações da demonstração. Antes de salvar, joga a gulosa no modo novo e imprime o resultado.
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import torch

from monstervale_ia.rede import RedePolitica, deduzir_formato, expandir_pesos


def jogar_gulosa_nova(rede: RedePolitica, fase: str) -> dict:
    """Gulosa da rede no modo decidir-no-surgimento: resumo de ``agentes.jogar`` (com quadro e chamadas no meio)."""
    from monstervale_ia.agentes import jogar
    from monstervale_ia.ambiente import AmbienteMonstervale
    from monstervale_ia.imitacao import SEMENTE_REPETICAO
    from monstervale_ia.ppo import escolher

    rede.eval()
    env = AmbienteMonstervale(fase, decidir_no_surgimento=True)
    return jogar(env, lambda e, rng: escolher(rede, e._observacao(), e.action_masks(), True, rng), SEMENTE_REPETICAO)


def _imitar_antiga(formato_antigo: dict, estado_antigo: dict, rede_nova: RedePolitica, fase: str,
                   epocas: int, coef_valor: float) -> dict:
    """Treina ``rede_nova`` para repetir a gulosa da rede antiga (com ESPERAR no meio da onda)."""
    from monstervale_ia.imitacao import demonstracao_com_esperar, treinar_imitacao

    antiga = RedePolitica(**formato_antigo)
    antiga.load_state_dict(estado_antigo)
    antiga.eval()
    demo = demonstracao_com_esperar(antiga, fase)
    print(f"demonstração da rede antiga: {demo.estado} {demo.estrelas} estrelas, {demo.vidas} vidas,"
          f" {demo.quadros / 3600:.2f} min, {len(demo)} passos")
    historico = treinar_imitacao(rede_nova, [demo], epocas=epocas, coef_valor=coef_valor, parar_em_acuracia=1.0)
    final = historico[-1]
    print(f"imitação: {final['epoca']}/{epocas} épocas, acerto {final['acuracia']:.4f}")
    if final["acuracia"] < 1.0:
        print("AVISO: a rede não chegou a 100% de acerto na demonstração")
    rede_nova.eval()
    r = jogar_gulosa_nova(rede_nova, fase)
    print(f"gulosa da rede expandida e imitada (modo novo): {r['estado']} {r['estrelas']} estrelas, {r['vidas']} vidas,"
          f" {r['quadro'] / 3600:.2f} min, chamadas no meio da onda: {r['chamadas_no_meio']}")
    return {"fase": fase, "epocas": final["epoca"], "acuracia": final["acuracia"], "coef_valor": coef_valor}


def expandir_arquivo(
    antiga: str | Path, saida: str | Path, globais_novos: int, acoes_globais: int, margem_esperar: float = 5.0,
    imitar_fase: str | None = None, epocas: int = 300, coef_valor: float = 0.0,
) -> dict:
    """Lê ``antiga`` ({"rede", "config"}), grava ``saida`` no mesmo formato e devolve o conteúdo."""
    salvo = torch.load(antiga, map_location="cpu", weights_only=False)
    formato = deduzir_formato(salvo["rede"])
    formato_antigo = dict(formato)
    if acoes_globais < formato["acoes_globais"]:
        raise ValueError(f"--acoes-globais {acoes_globais} é menor que as {formato['acoes_globais']} da rede antiga")
    formato["tamanho_global"] += globais_novos
    formato["acoes_globais"] = acoes_globais
    rede_nova = RedePolitica(**formato)
    rede_nova.load_state_dict(expandir_pesos(salvo["rede"], rede_nova, margem_esperar))

    imitacao = None
    if imitar_fase:
        imitacao = _imitar_antiga(formato_antigo, salvo["rede"], rede_nova, imitar_fase, epocas, coef_valor)

    config = copy.deepcopy(salvo.get("config", {}))
    # o que o ConfigPPO.rede precisa para recriar a rede (criar_rede deduz o resto do ambiente)
    config["rede"] = {**config.get("rede", {}), "acoes_globais": acoes_globais}
    config["expandida_de"] = str(antiga)
    if imitacao:
        config["imitada_em"] = imitacao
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
    p.add_argument("--imitar-fase", default=None, help="depois de expandir, imita a rede antiga nesta fase")
    p.add_argument("--epocas", type=int, default=300, help="máximo de épocas da imitação")
    p.add_argument("--coef-valor", type=float, default=0.0, help="peso da perda de valor na imitação")
    p.add_argument("--saida", required=True)
    a = p.parse_args()
    expandir_arquivo(a.antiga, a.saida, a.globais_novos, a.acoes_globais, a.margem_esperar, a.imitar_fase, a.epocas, a.coef_valor)
    print(f"rede expandida gravada em {a.saida}")


if __name__ == "__main__":
    main()
