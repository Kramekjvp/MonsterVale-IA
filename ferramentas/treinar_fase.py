"""Treina o PPO numa fase do Monstervale (M6: Fase 1).

A cada `--avaliar-a-cada` atualizações, a política gulosa joga uma partida
(o jogo é determinístico: uma basta) e o resultado vai para o TensorBoard.
A melhor rede pela fração de partidas 3★ do treino (janela das últimas K partidas,
política sorteada) fica em `melhor_rede.pt`; a última, em
`rede.pt`; `checkpoint.pt` permite retomar um treino interrompido.

Uso:
  uv run python ferramentas/treinar_fase.py --fase level_01 --passos 2000000 --nome f1_s1
  uv run python ferramentas/treinar_fase.py --nome f1_s1 --retomar     # continua de onde parou, com a config salva
  uv run python ferramentas/treinar_fase.py --fase level_02 --nome f2 --partir-de resultados/m6/level_01_rede_1M.pt --parar-em 0.95
  uv run python ferramentas/treinar_fase.py --fase level_02 --nome f2 --bloquear warrior --fracao-bloqueio 0.25
  uv run python ferramentas/treinar_fase.py --fase level_02 --nome f2 --inicio-tardio 0.3 --onda-inicio 9
  uv run python ferramentas/treinar_fase.py --fase level_02 --nome f2 --partir-de resultados/treinos/f2_imitacao/rede_imitada.pt --imitacao-coef 0.5 --imitacao-ate 0.5
  # etapa C (rapidez): premia ganhar rápido; a melhor rede vira a mais rápida entre as que tiram 3★
  uv run python ferramentas/treinar_fase.py --fase level_02 --nome f2_rapida --partir-de resultados/treinos/f2/melhor_rede.pt --peso-tempo 0.1 --bonus-perfeita 0.25 --portao-tres-estrelas 0.9 --portao-vidas 20
  uv run python ferramentas/demo_da_rede.py resultados/treinos/f2/melhor_rede.pt --fase level_02 --saida resultados/demos_f2.pt   # depois: --demos resultados/demos_f2.pt --imitacao-coef 0.5
  # etapa C2: decide também no meio da onda (ação esperar); a rede de antes precisa ser expandida (expandir_rede.py)
  uv run python ferramentas/expandir_rede.py resultados/treinos/f2/melhor_rede.pt --globais-novos 3 --acoes-globais 2 --saida resultados/f2_c2.pt
  uv run python ferramentas/treinar_fase.py --fase level_02 --nome f2_c2 --partir-de resultados/f2_c2.pt --decidir-no-surgimento --peso-tempo 0.1
  uv run tensorboard --logdir resultados/treinos
  uv run python ferramentas/avaliar_agente.py resultados/treinos/f1_s1/melhor_rede.pt --fase level_01 --processos 8
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import sys
from pathlib import Path

import numpy as np

from monstervale_ia.agentes import jogar
from monstervale_ia.ambiente import TIPOS_POR_CELULA, AmbienteMonstervale, Recompensas
from monstervale_ia.avaliacao import adicionar_flags_pontos, pontos_dos_argumentos, so_pontos_diferentes

RAIZ = Path(__file__).resolve().parent.parent


def escolher_chave_e_portao(
    peso_tempo: float, portao_tres_estrelas: float = 0.0, portao_vidas: float = 0.0,
) -> tuple[str, dict]:
    """(chave_melhor, portao_melhor) conforme as flags. Sem peso de tempo: como antes (portão vazio)."""
    if peso_tempo <= 0:
        return "janela/tres_estrelas", {}
    portao = {"avaliacao/estrelas": 3}
    if portao_tres_estrelas > 0:
        portao["janela/tres_estrelas"] = portao_tres_estrelas
    if portao_vidas > 0:
        portao["avaliacao/vidas"] = portao_vidas
    return "avaliacao/rapidez", portao


def recompensas_para_salvar(recompensas: Recompensas) -> dict:
    """Campos de Recompensas para o ambiente.json; vazio quando é o padrão (treinos antigos não mudam)."""
    return {} if recompensas == Recompensas() else dataclasses.asdict(recompensas)


def verificar_rede_inicial(rede_pt: str, decidir_no_surgimento: bool) -> None:
    """Erro claro se --partir-de é uma rede de 1 saída global (modo antigo) e o modo C2 está ligado."""
    from monstervale_ia.agente_rede import modo_da_rede

    if decidir_no_surgimento and not modo_da_rede(rede_pt):
        raise SystemExit(
            f"erro: {rede_pt} é uma rede do modo antigo (1 saída global) e --decidir-no-surgimento está ligado."
            " Expanda a rede antes: uv run python ferramentas/expandir_rede.py REDE.pt --globais-novos 3"
            " --acoes-globais 2 --saida NOVA.pt"
        )


def _jogar_gulosa(
    rede, fase: str, recompensas: Recompensas, decidir_no_surgimento: bool = False, decidir_por_ouro: bool = False,
    pontos: dict | None = None,
) -> dict:
    from monstervale_ia.ppo import escolher  # aqui dentro: o topo do script roda nos filhos (spawn), sem torch

    rede.eval()

    def agir(env: AmbienteMonstervale, rng: np.random.Generator) -> int:
        return escolher(rede, env._observacao(), env.action_masks(), True, rng)

    opcoes = {"decidir_por_ouro": True, **so_pontos_diferentes(pontos)} if decidir_por_ouro else {}  # desligado: o ambiente fica como antes
    return jogar(
        AmbienteMonstervale(fase, recompensas=recompensas, decidir_no_surgimento=decidir_no_surgimento, **opcoes), agir, 0)


def medir_tempo_referencia(
    rede_pt: str, fase: str, decidir_no_surgimento: bool = False, decidir_por_ouro: bool = False,
    pontos: dict | None = None,
) -> float:
    """Duração (segundos de jogo) da partida gulosa da rede salva: quadros / 60 (no mesmo modo do treino)."""
    from monstervale_ia.agente_rede import carregar_rede

    rede = carregar_rede(rede_pt, fase)
    return _jogar_gulosa(rede, fase, Recompensas(), decidir_no_surgimento, decidir_por_ouro, pontos)["quadro"] / 60.0


def avaliar_gulosa(
    rede, passo: int, fase: str, recompensas: Recompensas = Recompensas(), decidir_no_surgimento: bool = False,
    decidir_por_ouro: bool = False, pontos: dict | None = None,
) -> dict:
    """Uma partida gulosa (determinística) com a rede atual, com as mesmas recompensas e o mesmo modo do treino."""
    r = _jogar_gulosa(rede, fase, recompensas, decidir_no_surgimento, decidir_por_ouro, pontos)
    rede.train()
    minutos = r["quadro"] / 3600.0
    return {
        "retorno": r["retorno"], "estrelas": r["estrelas"], "vidas": r["vidas"],
        "onda": r["onda"], "venceu": float(r["estado"] == "won"),
        "minutos": minutos, "rapidez": -minutos,
        **{c: float(v) for c, v in r.items() if c.startswith("colocou_")},
    }


def ler_ambiente(pasta: Path) -> dict:
    """Opções do ambiente do treino salvo. Treinos antigos só têm fase.txt (sem bloqueio nem início tardio)."""
    arquivo = pasta / "ambiente.json"
    if arquivo.exists():
        dados = json.loads(arquivo.read_text(encoding="utf-8"))
        return {"fase": dados["fase"], "bloqueio": tuple(dados.get("bloqueio", ())),
                "fracao_bloqueio": float(dados.get("fracao_bloqueio", 0.0)),
                "inicio_tardio": float(dados.get("inicio_tardio", 0.0)),
                "onda_inicio_tardio": int(dados.get("onda_inicio_tardio", 9)),
                "max_instantaneos": int(dados.get("max_instantaneos", 16)),
                "recompensas": dict(dados.get("recompensas", {})),
                "decidir_no_surgimento": bool(dados.get("decidir_no_surgimento", False)),
                "decidir_por_ouro": bool(dados.get("decidir_por_ouro", False)),
                **so_pontos_diferentes(dados)}
    fase = (pasta / "fase.txt").read_text(encoding="utf-8").strip()
    return {"fase": fase, "bloqueio": (), "fracao_bloqueio": 0.0,
            "inicio_tardio": 0.0, "onda_inicio_tardio": 9, "max_instantaneos": 16, "recompensas": {},
            "decidir_no_surgimento": False, "decidir_por_ouro": False}  # sem pontos: padrão do ambiente


def herdar_pontos(partir_de: str | None, decidir_por_ouro: bool, pontos: dict) -> tuple[bool, dict]:
    """(decidir_por_ouro, pontos) finais: as flags mandam; o que faltar vem da config da rede de --partir-de.

    Sem herança o treino a partir de uma rede C3 voltaria em silêncio ao modo esparso. Pontos só valem no
    modo por ouro; devolve só os pontos diferentes do padrão.
    """
    if partir_de:
        from monstervale_ia.agente_rede import pontos_da_rede, por_ouro_da_rede
        decidir_por_ouro = por_ouro_da_rede(partir_de, True if decidir_por_ouro else None)
        if decidir_por_ouro:
            pontos = pontos_da_rede(partir_de, pontos)
    return decidir_por_ouro, so_pontos_diferentes(pontos) if decidir_por_ouro else dict(pontos)


def ambiente_pontos_completos(pontos: dict) -> dict:
    from monstervale_ia.avaliacao import PADRAO_PONTOS
    return {**PADRAO_PONTOS, **pontos}


def opcoes_do_ambiente(ambiente: dict) -> dict:
    """Argumentos (além da fase) da fábrica do AmbienteMonstervale a partir do dicionário de ler_ambiente."""
    opcoes = {k: ambiente[k] for k in ("bloqueio", "fracao_bloqueio")}
    if ambiente.get("recompensas"):  # padrão: a fábrica fica como antes
        opcoes["recompensas"] = Recompensas(**ambiente["recompensas"])
    if ambiente.get("decidir_no_surgimento"):  # desligado: a fábrica fica como antes
        opcoes["decidir_no_surgimento"] = True
    if ambiente.get("decidir_por_ouro"):  # desligado: a fábrica fica como antes
        opcoes["decidir_por_ouro"] = True
        opcoes.update(so_pontos_diferentes(ambiente))  # só os diferentes do padrão
    if ambiente.get("inicio_tardio", 0.0) > 0:  # desligado: a fábrica fica como antes
        opcoes.update({k: ambiente[k] for k in ("inicio_tardio", "onda_inicio_tardio", "max_instantaneos")})
    return opcoes


def principal() -> None:
    import torch

    from monstervale_ia.imitacao import PASTA_PARTIDAS
    from monstervale_ia.ppo import ConfigPPO, treinar

    # No Windows, com a saída redirecionada (> log.txt), o padrão é cp1252, que não tem ★ nem →.
    # Antes do parse_args: o --help também escreve na saída.
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser()
    parser.add_argument("--fase", default="level_01")
    parser.add_argument("--nome", required=True, help="pasta em resultados/treinos/")
    parser.add_argument("--passos", type=int, default=2_000_000)
    parser.add_argument("--ambientes", type=int, default=24)
    parser.add_argument("--passos-por-coleta", type=int, default=128)
    parser.add_argument("--gamma", type=float, default=0.999)
    parser.add_argument("--taxa", type=float, default=2.5e-4)
    parser.add_argument("--entropia", type=float, default=0.01)
    parser.add_argument("--semente", type=int, default=1)
    parser.add_argument("--avaliar-a-cada", type=int, default=10, help="atualizações")
    parser.add_argument("--salvar-a-cada", type=int, default=10, help="atualizações")
    parser.add_argument("--partir-de", default=None, help="rede.pt/melhor_rede.pt de onde começar (pesos; otimizador novo)")
    parser.add_argument("--parar-em", type=float, default=0.0,
                        help="para quando janela/tres_estrelas >= x e a avaliação gulosa tirar 3★ (0 = não para)")
    parser.add_argument("--janela", type=int, default=200, help="partidas da janela de treino")
    parser.add_argument("--bloquear", action="append", default=[], metavar="CLASSE",
                        help="classe que pode ficar bloqueada (exploração forçada; pode repetir; ex.: warrior)")
    parser.add_argument("--fracao-bloqueio", type=float, default=0.0,
                        help="fração ≈ de partidas de treino com uma classe de --bloquear bloqueada (0 = nenhuma)")
    parser.add_argument("--inicio-tardio", type=float, default=0.0, metavar="X",
                        help="fração ≈ de partidas de treino que começam de um instantâneo de fase de construção tardia"
                             " (currículo; o reservatório não vai no checkpoint: no --retomar recomeça vazio)")
    parser.add_argument("--onda-inicio", type=int, default=9, metavar="K",
                        help="só guarda instantâneos antes de chamar a onda K (1-based) ou depois")
    parser.add_argument("--max-instantaneos", type=int, default=16, metavar="M",
                        help="tamanho do reservatório de instantâneos de cada ambiente")
    parser.add_argument("--bonus-novidade", type=float, default=0.0, metavar="B",
                        help="β0 do bônus de novidade por contagem de composição de exército (0 = desligado)")
    parser.add_argument("--bonus-ate", type=float, default=0.5, metavar="F",
                        help="fração do total de passos em que o bônus de novidade chega a 0")
    parser.add_argument("--imitacao-coef", type=float, default=0.0, metavar="C",
                        help="peso da perda auxiliar de imitação das partidas humanas (0 = desligada)")
    parser.add_argument("--imitacao-ate", type=float, default=0.5, metavar="F",
                        help="fração do total de passos em que o peso da imitação chega a 0")
    parser.add_argument("--imitacao-fase", default=None, metavar="FASE",
                        help="fase das partidas humanas a imitar (padrão: --fase)")
    parser.add_argument("--imitacao-estrelas", type=int, default=3, metavar="K",
                        help="estrelas mínimas da repetição no ambiente para a partida humana virar demonstração")
    parser.add_argument("--pasta-partidas", default=str(PASTA_PARTIDAS), metavar="PASTA",
                        help="pasta com as partidas partida_*_<fase>.json a imitar (padrão: as do jogo)")
    parser.add_argument("--peso-tempo", type=float, default=0.0, metavar="P",
                        help="peso da recompensa de tempo (etapa C; 0 = desligada). Com P > 0 a melhor rede é a mais"
                             " rápida entre as que tiram 3★ na avaliação")
    parser.add_argument("--tempo-referencia", type=float, default=0.0, metavar="S",
                        help="segundos de jogo que normalizam a recompensa de tempo (0 = medir: partida gulosa da"
                             " rede de --partir-de)")
    parser.add_argument("--bonus-perfeita", type=float, default=0.0, metavar="B",
                        help="bônus de vitória sem perder vidas (0 = desligado)")
    parser.add_argument("--portao-tres-estrelas", type=float, default=0.0, metavar="X",
                        help="com --peso-tempo: só grava melhor_rede.pt com janela/tres_estrelas >= X (0 = sem portão)")
    parser.add_argument("--portao-vidas", type=float, default=0.0, metavar="V",
                        help="com --peso-tempo: só grava melhor_rede.pt com avaliacao/vidas >= V (0 = sem portão)")
    parser.add_argument("--decidir-no-surgimento", action="store_true",
                        help="etapa C2: a rede também decide quando a onda termina de surgir (ação esperar). Exige"
                             " --partir-de de uma rede do modo novo (expandir_rede.py) ou treino do zero")
    parser.add_argument("--decidir-por-ouro", action="store_true",
                        help="etapa C3: com --decidir-no-surgimento, a onda também para no meio quando o ouro passa a"
                             " pagar uma ação (a rede C2 serve sem mudança). Fica gravado em ambiente.json")
    adicionar_flags_pontos(parser)
    parser.add_argument("--demos", default=None, metavar="CAMINHO",
                        help="arquivo de imitacao.salvar_demos usado como demonstrações (no lugar das partidas humanas)"
                             " quando --imitacao-coef > 0")
    parser.add_argument("--retomar", action="store_true",
                        help="continua o treino da pasta com a config e a fase salvas (os outros argumentos são ignorados)")
    args = parser.parse_args()

    pasta = RAIZ / "resultados" / "treinos" / args.nome
    if args.retomar:
        # A config original manda (passos, ambientes, gamma...): retomar com outra mudaria o treino no meio.
        salva = json.loads((pasta / "config.json").read_text(encoding="utf-8"))
        config = ConfigPPO(**{**salva, "pasta": str(pasta)})
        ambiente = ler_ambiente(pasta)  # a fase e o bloqueio não estão na ConfigPPO
        args.fase = ambiente["fase"]
        print(f"retomando {pasta.name} em {args.fase} com a config salva"
              f" ({config.total_passos} passos, {config.n_ambientes} ambientes)")
    else:
        if args.peso_tempo > 0 and not args.partir_de and args.tempo_referencia <= 0:
            parser.error("--peso-tempo > 0 precisa de --partir-de (para medir o tempo de referência)"
                         " ou de --tempo-referencia")
        pontos = pontos_dos_argumentos(args)
        args.decidir_por_ouro, pontos = herdar_pontos(args.partir_de, args.decidir_por_ouro, pontos)
        if args.decidir_por_ouro and not args.decidir_no_surgimento:
            if args.partir_de:  # herdado da rede: o modo por ouro só existe com decisão no surgimento
                args.decidir_no_surgimento = True
            else:
                parser.error("--decidir-por-ouro exige --decidir-no-surgimento")
        if pontos and not args.decidir_por_ouro:
            parser.error("--ganho-ouro-parada, --max-pontos-ouro, --intervalo-min-ouro e --config-pontos"
                         " exigem --decidir-por-ouro")
        if args.partir_de:
            verificar_rede_inicial(args.partir_de, args.decidir_no_surgimento)
        recompensas = Recompensas()
        if args.peso_tempo > 0 or args.bonus_perfeita > 0:
            referencia = args.tempo_referencia
            if args.peso_tempo > 0 and referencia <= 0:
                referencia = medir_tempo_referencia(
                    args.partir_de, args.fase, args.decidir_no_surgimento, args.decidir_por_ouro, so_pontos_diferentes(pontos))
                print(f"tempo de referência medido: {referencia:.1f} s")
            recompensas = Recompensas(tempo=args.peso_tempo, tempo_referencia=referencia, perfeita=args.bonus_perfeita)
        chave_melhor, portao_melhor = escolher_chave_e_portao(
            args.peso_tempo, args.portao_tres_estrelas, args.portao_vidas)
        pasta.mkdir(parents=True, exist_ok=True)
        (pasta / "fase.txt").write_text(args.fase, encoding="utf-8")
        ambiente = {"fase": args.fase, "bloqueio": tuple(args.bloquear), "fracao_bloqueio": args.fracao_bloqueio}
        if args.inicio_tardio > 0:  # só grava quando ligado: ambiente.json de antes continua igual
            ambiente.update({"inicio_tardio": args.inicio_tardio, "onda_inicio_tardio": args.onda_inicio,
                             "max_instantaneos": args.max_instantaneos})
        if args.decidir_no_surgimento:  # só grava quando ligado: ambiente.json de antes continua igual
            ambiente["decidir_no_surgimento"] = True
        if args.decidir_por_ouro:  # idem; o agente_rede.por_ouro_da_rede lê daqui quando o .pt não diz
            ambiente["decidir_por_ouro"] = True
            ambiente.update(so_pontos_diferentes(pontos))  # só quando diferentes do padrão
            print(f"ambiente do treino: decidir_por_ouro, pontos {ambiente_pontos_completos(pontos)}")
        if recompensas != Recompensas():  # só grava quando diferente do padrão
            ambiente["recompensas"] = recompensas_para_salvar(recompensas)
        (pasta / "ambiente.json").write_text(
            json.dumps({**ambiente, "bloqueio": list(ambiente["bloqueio"])}, indent=2), encoding="utf-8")
        config = ConfigPPO(
            total_passos=args.passos, n_ambientes=args.ambientes, passos_por_coleta=args.passos_por_coleta,
            gamma=args.gamma, taxa_aprendizado=args.taxa, coef_entropia=args.entropia,
            semente=args.semente, assincrono=True, dispositivo="auto", pasta=str(pasta),
            avaliar_a_cada=args.avaliar_a_cada, salvar_a_cada=args.salvar_a_cada, chave_melhor=chave_melhor, portao_melhor=portao_melhor,
            janela_partidas=args.janela, rede_inicial=args.partir_de,
            bonus_novidade=args.bonus_novidade, bonus_novidade_ate=args.bonus_ate,
            coef_imitacao=args.imitacao_coef, imitacao_ate=args.imitacao_ate,
            demos_imitacao=((args.demos if args.demos else
                             {"fase": args.imitacao_fase or args.fase, "estrelas_minimas": args.imitacao_estrelas,
                              # só entra quando diferente do padrão: a config (e os hashes) de antes não mudam
                              **({"pasta": args.pasta_partidas} if Path(args.pasta_partidas) != PASTA_PARTIDAS else {})})
                            if args.imitacao_coef > 0 else None),
            criterio_parada=({"janela/tres_estrelas": args.parar_em, "avaliacao/estrelas": 3} if args.parar_em > 0 else {}),
        )
    rede, historico = treinar(
        functools.partial(AmbienteMonstervale, args.fase, **opcoes_do_ambiente(ambiente)), TIPOS_POR_CELULA, config,
        avaliacao=functools.partial(avaliar_gulosa, fase=args.fase,
                                    recompensas=Recompensas(**ambiente.get("recompensas", {})),
                                    decidir_no_surgimento=ambiente.get("decidir_no_surgimento", False),
                                    decidir_por_ouro=ambiente.get("decidir_por_ouro", False),
                                    pontos=so_pontos_diferentes(ambiente)),
        retomar=args.retomar,
    )
    for h in historico:
        if "avaliacao/retorno" in h:
            print(f"passo {h['passo']:>8d}  treino {h.get('partida/retorno', float('nan')):+.2f}"
                  f"  guloso {h['avaliacao/retorno']:+.2f} ({h['avaliacao/estrelas']:.0f}★,"
                  f" {h['avaliacao/vidas']:.0f} vidas)  entropia {h['entropia']:.2f}"
                  f"  {h['passos_por_segundo']:.0f} passos/s")
    finais = [h for h in historico if "janela/tres_estrelas" in h]
    if finais:
        print(f"janela/tres_estrelas final: {finais[-1]['janela/tres_estrelas']:.3f}"
              f" (vitórias {finais[-1]['janela/vitorias']:.3f})")
    if any("parou_cedo" in h for h in historico):
        print(f"parou cedo no passo {historico[-1]['passo']}")
    print(f"CUDA: {torch.cuda.is_available()}  → {config.pasta}")


if __name__ == "__main__":
    principal()
