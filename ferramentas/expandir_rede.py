"""Expande uma rede treinada para um ambiente com mais globais e a ação "esperar" (etapa C2).

A rede nova joga igual à antiga nas situações antigas: as colunas dos globais novos
são zero, e a linha de "esperar" é cópia da de "chamar" com uma margem somada ao viés
(nota de esperar = nota de chamar + margem, em qualquer estado).

Uso:
  uv run python ferramentas/expandir_rede.py ANTIGA.pt --globais-novos 3 --acoes-globais 2 \\
      --saida NOVA.pt [--margem-esperar 5] [--destilar-fase level_02 [--partidas 64] [--epocas 300] [--coef-valor 1] [--prob-esperar-meio 1]]

Com --destilar-fase, depois de expandir a rede nova copia a política E o valor da rede ANTIGA
(imitacao.destilacao_com_esperar + destilar): partidas sorteadas da antiga no modo antigo, repetidas no modo
novo com ESPERAR (alvo one-hot) no meio da onda. Antes de salvar, imprime a gulosa e a sorteada (40 partidas)
da rede antiga e da nova.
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


def _destilar_antiga(formato_antigo: dict, estado_antigo: dict, rede_nova: RedePolitica, fase: str,
                     partidas: int, epocas: int, coef_valor: float, kl_alvo: float,
                     prob_esperar_meio: float = 1.0) -> dict:
    """Destila política e valor da rede antiga na ``rede_nova`` e confere o jogo no modo novo."""
    from monstervale_ia.imitacao import destilacao_com_esperar, destilar, jogar_sorteada

    antiga = RedePolitica(**formato_antigo)
    antiga.load_state_dict(estado_antigo)
    antiga.eval()
    # sementes de treino longe das 0..39 da avaliação
    exemplos = destilacao_com_esperar(antiga, fase, partidas=partidas, semente=1000,
                                      prob_esperar_meio=prob_esperar_meio)
    print(f"destilação: {len(exemplos)} exemplos de {partidas} partidas ({int(exemplos.tem_valor.sum())} com valor)")
    historico = destilar(rede_nova, exemplos, epocas=epocas, coef_valor=coef_valor, parar_em_kl=kl_alvo, imprimir_a_cada=10)
    final = historico[-1]
    print(f"destilação: {final['epoca']}/{epocas} épocas, KL {final['kl']:.5f}, erro médio de valor {final['erro_valor']:.4f}")
    if final["kl"] >= kl_alvo:
        print(f"AVISO: a KL não chegou a {kl_alvo}")
    r = jogar_gulosa_nova(rede_nova, fase)
    print(f"gulosa da rede expandida (modo novo): {r['estado']} {r['estrelas']} estrelas, {r['vidas']} vidas,"
          f" {r['quadro'] / 3600:.2f} min, chamadas no meio da onda: {r['chamadas_no_meio']}")
    sementes = range(40)
    s_antiga, s_nova = jogar_sorteada(antiga, fase, sementes), jogar_sorteada(rede_nova, fase, sementes)
    for nome, x in (("antiga (modo antigo)", s_antiga), ("nova (modo novo)", s_nova)):
        print(f"sorteada {nome}, 40 partidas: vitórias {x['vitorias']:.0%}, 3 estrelas {x['tres_estrelas']:.0%},"
              f" vidas {x['vidas']:.1f}, chamadas no meio {x['chamadas_no_meio']:.2f}")
    return {"fase": fase, "partidas": partidas, "epocas": final["epoca"], "kl": final["kl"],
            "erro_valor": final["erro_valor"], "coef_valor": coef_valor, "prob_esperar_meio": prob_esperar_meio,
            "sorteada_antiga": s_antiga, "sorteada_nova": s_nova}


def expandir_arquivo(
    antiga: str | Path, saida: str | Path, globais_novos: int, acoes_globais: int, margem_esperar: float = 5.0,
    destilar_fase: str | None = None, partidas: int = 64, epocas: int = 300, coef_valor: float = 1.0,
    kl_alvo: float = 2e-4, prob_esperar_meio: float = 1.0,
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

    destilacao = None
    if destilar_fase:
        destilacao = _destilar_antiga(formato_antigo, salvo["rede"], rede_nova, destilar_fase, partidas, epocas, coef_valor, kl_alvo,
                                   prob_esperar_meio)

    config = copy.deepcopy(salvo.get("config", {}))
    # o que o ConfigPPO.rede precisa para recriar a rede (criar_rede deduz o resto do ambiente)
    config["rede"] = {**config.get("rede", {}), "acoes_globais": acoes_globais}
    config["expandida_de"] = str(antiga)
    if destilacao:
        config["destilada_em"] = destilacao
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
    p.add_argument("--destilar-fase", default=None, help="depois de expandir, destila a rede antiga nesta fase")
    p.add_argument("--partidas", type=int, default=64, help="partidas sorteadas da rede antiga para destilar")
    p.add_argument("--epocas", type=int, default=300, help="máximo de épocas da destilação")
    p.add_argument("--coef-valor", type=float, default=1.0, help="peso da perda de valor na destilação")
    p.add_argument("--kl-alvo", type=float, default=2e-4, help="a destilação para quando a KL média fica abaixo disto")
    p.add_argument("--prob-esperar-meio", type=float, default=1.0,
                   help="alvo de esperar no meio da onda (o resto vai para chamar, se a máscara permitir)")
    p.add_argument("--saida", required=True)
    a = p.parse_args()
    expandir_arquivo(a.antiga, a.saida, a.globais_novos, a.acoes_globais, a.margem_esperar, a.destilar_fase, a.partidas, a.epocas, a.coef_valor, a.kl_alvo,
                    a.prob_esperar_meio)
    print(f"rede expandida gravada em {a.saida}")


if __name__ == "__main__":
    main()
