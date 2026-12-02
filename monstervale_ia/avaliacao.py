"""Avaliação de agentes: resultados por fase, variante perturbada e régua humana.

Usado pelas linhas de base (M4) e, depois, para decidir se uma fase foi
"dominada" (decisão 12 do plano):

- a política gulosa vence com 3★, e
- a política com sorteio tira 3★ em ≥ 80% de 100 partidas;
- em todo relatório: robustez na variante perturbada e comparação com a
  melhor partida humana.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from monstervale_ia.agentes import Agente, jogar
from monstervale_ia.ambiente import AmbienteMonstervale
from monstervale_ia.dados_jogo import carregar_fase

RAIZ = Path(__file__).resolve().parent.parent
PARTIDAS_HUMANAS = RAIZ / "testes" / "referencias" / "partidas.json"
LIMIARES_ESTRELAS = [0.5, 0.9]


# --- Variante perturbada -----------------------------------------------------------------

def perturbar_fase(fase: dict, semente: int, tempo: float = 0.10, monstros: int = 1) -> dict:
    """Cópia da fase com cada grupo de cada onda levemente alterado.

    Intervalo e atraso de surgimento multiplicados por um valor em [1 − tempo, 1 + tempo];
    quantidade de monstros somada de −monstros a +monstros (mínimo 1). As regras e o
    mapa não mudam: só a "partitura" das ondas. Serve para medir se o agente
    joga ou só decorou a sequência exata de um jogo determinístico.
    """
    rng = np.random.default_rng(semente)
    nova = copy.deepcopy(fase)
    for onda in nova["waves"]:
        for grupo in onda["groups"]:
            grupo["interval"] = float(grupo["interval"]) * rng.uniform(1 - tempo, 1 + tempo)
            grupo["delay"] = float(grupo["delay"]) * rng.uniform(1 - tempo, 1 + tempo)
            grupo["count"] = max(1, int(grupo["count"]) + int(rng.integers(-monstros, monstros + 1)))
    return nova


# Parâmetros dos pontos de parada por ouro (C3) e seus padrões no ambiente. Só os diferentes do padrão são gravados.
PADRAO_PONTOS = {"ganho_ouro_parada": 0, "max_pontos_ouro": 6, "intervalo_min_ouro": 120}


def so_pontos_diferentes(pontos: dict | None) -> dict:
    """Mantém só as chaves conhecidas cujo valor difere do padrão (``None`` também sai): {} = ambiente como antes."""
    return {k: int(v) for k, v in (pontos or {}).items() if k in PADRAO_PONTOS and v is not None and int(v) != PADRAO_PONTOS[k]}


def adicionar_flags_pontos(parser) -> None:
    """Flags dos pontos de parada por ouro (todas ``None`` quando não dadas), iguais em todas as ferramentas."""
    parser.add_argument("--ganho-ouro-parada", type=int, default=None, metavar="X",
                        help=f"C3 denso: também para quando o ouro sobe >= X (padrão do ambiente: {PADRAO_PONTOS['ganho_ouro_parada']})")
    parser.add_argument("--max-pontos-ouro", type=int, default=None, metavar="N",
                        help=f"C3: máximo de paradas por onda (padrão do ambiente: {PADRAO_PONTOS['max_pontos_ouro']})")
    parser.add_argument("--intervalo-min-ouro", type=int, default=None, metavar="Q",
                        help=f"C3: quadros mínimos entre paradas (padrão do ambiente: {PADRAO_PONTOS['intervalo_min_ouro']})")
    parser.add_argument("--config-pontos", type=Path, default=None, metavar="CAMINHO",
                        help="config.json da busca (etapa D): lê dele os 3 parâmetros; as flags acima mandam sobre ele")


def pontos_dos_argumentos(args) -> dict:
    """Pontos pedidos na linha de comando: flags > ``--config-pontos``. Só o que foi dado ({} = nada)."""
    dados = {}
    if getattr(args, "config_pontos", None) is not None:
        lido = json.loads(Path(args.config_pontos).read_text(encoding="utf-8"))
        dados = {k: lido["parametros"][k] for k in PADRAO_PONTOS if k in lido.get("parametros", {})}
    for k in PADRAO_PONTOS:
        if getattr(args, k, None) is not None:
            dados[k] = getattr(args, k)
    return {k: int(v) for k, v in dados.items()}


def ambiente(
    fase: str, perturbacao: int | None = None, gravar: bool = False, decidir_no_surgimento: bool = False,
    decidir_por_ouro: bool = False, pontos: dict | None = None,
) -> AmbienteMonstervale:
    opcoes = {"decidir_por_ouro": True, **so_pontos_diferentes(pontos)} if decidir_por_ouro else {}  # desligado: como antes
    env = AmbienteMonstervale(fase, gravar=gravar, decidir_no_surgimento=decidir_no_surgimento, **opcoes)
    if perturbacao is not None:
        env._dados_fase = perturbar_fase(carregar_fase(fase), perturbacao)
    return env


# --- Resultados ---------------------------------------------------------------------------

def _fmt(valor: float | None, formato: str) -> str:
    """Campo ausente (JSON antigo) aparece como "—", não como um 0 falso."""
    return "—" if valor is None else format(valor, formato)


@dataclass
class Resultado:
    fase: str
    agente: str
    partidas: int
    vitorias: float  # fração
    tres_estrelas: float  # fração
    estrelas_media: float
    vidas_media: float
    onda_media: float
    retorno_medio: float
    minutos_medio: float
    ouro_medio: float | None = None  # ouro que sobrou no fim (None: JSON antigo, sem o campo)
    perfeitas: float | None = None  # fração das partidas vencidas com as vidas iniciais intactas
    minutos_desvio: float | None = None  # desvio-padrão dos minutos
    chamadas_no_meio: float | None = None  # média, por partida, de chamadas feitas no meio da onda (C2)

    def linha(self) -> str:
        return (
            f"| {self.agente} | {self.partidas} | {self.vitorias:.0%} | {self.tres_estrelas:.0%} | "
            f"{_fmt(self.perfeitas, '.0%')} | {self.estrelas_media:.2f} | {self.vidas_media:.1f} | {self.onda_media:.1f} | "
            f"{self.retorno_medio:+.2f} | {self.minutos_medio:.1f}"
            f"{'' if self.minutos_desvio is None else f' ± {self.minutos_desvio:.1f}'} | "
            f"{_fmt(self.ouro_medio, '.0f')} | {_fmt(self.chamadas_no_meio, '.1f')} |"
        )


CABECALHO = (
    "| Agente | Partidas | Vitórias | 3★ | Sem perder vidas | Estrelas (média) | Vidas | Onda | Retorno "
    "| Minutos (dp) | Ouro sobrando | Chamadas no meio da onda |\n"
    "|---|---|---|---|---|---|---|---|---|---|---|---|"
)


def _uma(args) -> dict:
    fase, fabrica, semente, perturbacao, decidir, por_ouro, pontos = args
    return jogar(
        ambiente(fase, perturbacao, decidir_no_surgimento=decidir, decidir_por_ouro=por_ouro, pontos=pontos),
        fabrica(), semente)


def avaliar(
    fase: str,
    nome: str,
    fabrica: Callable[[], Agente],
    sementes: list[int],
    perturbacoes: list[int | None] | None = None,
    processos: int = 1,
    decidir_no_surgimento: bool = False,
    decidir_por_ouro: bool = False,
    pontos: dict | None = None,
) -> Resultado:
    """Joga uma partida por (semente, perturbação) e resume.

    `fabrica` cria um agente novo por partida (agentes podem guardar estado).
    Sem `perturbacoes`, usa o jogo original. Com `decidir_no_surgimento`, o ambiente é o da etapa C2; com `decidir_por_ouro` também, o da C3.
    """
    perturbacoes = perturbacoes or [None]
    tarefas = [(fase, fabrica, s, p, decidir_no_surgimento, decidir_por_ouro, pontos) for p in perturbacoes for s in sementes]
    if processos > 1:
        with ProcessPoolExecutor(processos) as pool:
            resumos = list(pool.map(_uma, tarefas))
    else:
        resumos = [_uma(t) for t in tarefas]
    return resumir(fase, nome, resumos)


def resumir(fase: str, nome: str, resumos: list[dict]) -> Resultado:
    """Resume os resumos de partida (saída de `jogar`) num `Resultado`.

    `perfeitas` = partidas vencidas com as vidas iniciais da fase intactas, sobre todas as partidas.
    """
    n = len(resumos)
    vidas_iniciais = int(carregar_fase(fase)["lives"])
    minutos = [r["quadro"] / 3600 for r in resumos]
    return Resultado(
        fase=fase, agente=nome, partidas=n,
        vitorias=sum(r["estado"] == "won" for r in resumos) / n,
        tres_estrelas=sum(r["estrelas"] == 3 for r in resumos) / n,
        estrelas_media=float(np.mean([r["estrelas"] for r in resumos])),
        vidas_media=float(np.mean([r["vidas"] for r in resumos])),
        onda_media=float(np.mean([r["onda"] for r in resumos])),
        retorno_medio=float(np.mean([r["retorno"] for r in resumos])),
        minutos_medio=float(np.mean([r["quadro"] for r in resumos])) / 3600,
        ouro_medio=float(np.mean([r["ouro"] for r in resumos])),
        perfeitas=sum(r["estado"] == "won" and r["vidas"] >= vidas_iniciais for r in resumos) / n,
        minutos_desvio=float(np.std(minutos)),
        chamadas_no_meio=(
            float(np.mean([r["chamadas_no_meio"] for r in resumos]))
            if all("chamadas_no_meio" in r for r in resumos) else None
        ),
    )


# --- Etapa C: comparação com a rede de referência ------------------------------------------

TOLERANCIA_PP = 0.05  # queda aceita nos 3★ da sorteada, em relação à referência
TOLERANCIA_VITORIAS = 0.01  # 1 partida em 100
PISO_TRES_ESTRELAS = 0.80
META_MINUTOS = 0.90  # meta C1: gulosa em até 90% do tempo da referência
_EPS = 1e-9


def veredito_etapa_c(ref_gulosa: dict, ref_sorteada: dict, gulosa: dict, sorteada: dict) -> dict:
    """Portão e meta C1 da etapa C. Cada argumento é um `asdict(Resultado)` (ou um avaliacao.json antigo).

    Portão: gulosa nova vence com 3★ e vidas >= as da referência; sorteada nova com
    3★ >= max(80%, 3★ de referência − 5 pp) e vitórias >= as da referência − 1 pp.
    Meta C1: portão e gulosa nova em <= 90% dos minutos da gulosa de referência.
    """
    gulosa_ok = (
        gulosa["vitorias"] >= 1.0 - _EPS and gulosa["tres_estrelas"] >= 1.0 - _EPS
        and gulosa["vidas_media"] >= ref_gulosa["vidas_media"] - _EPS
    )
    minimo_3 = max(PISO_TRES_ESTRELAS, ref_sorteada["tres_estrelas"] - TOLERANCIA_PP)
    sorteada_ok = (
        sorteada["tres_estrelas"] >= minimo_3 - _EPS
        and sorteada["vitorias"] >= ref_sorteada["vitorias"] - TOLERANCIA_VITORIAS - _EPS
    )
    portao = bool(gulosa_ok and sorteada_ok)
    ref_min = ref_gulosa["minutos_medio"]
    return {
        "portao": portao,
        "gulosa_ok": bool(gulosa_ok),
        "sorteada_ok": bool(sorteada_ok),
        "minimo_tres_estrelas_sorteada": minimo_3,
        "meta_c1": bool(portao and gulosa["minutos_medio"] <= META_MINUTOS * ref_min + _EPS),
        "variacao_minutos_pct": (gulosa["minutos_medio"] / ref_min - 1.0) * 100.0 if ref_min else 0.0,
    }


# --- Régua humana -------------------------------------------------------------------------

def estrelas_por_vidas(vidas: int, vidas_iniciais: int = 20) -> int:
    razao = vidas / vidas_iniciais
    return 3 if razao >= LIMIARES_ESTRELAS[1] else 2 if razao >= LIMIARES_ESTRELAS[0] else 1


def melhor_humano(fase: str) -> dict | None:
    """A melhor partida humana da fase, repetida nas regras de hoje (testes/referencias/partidas.json).

    Melhor = venceu com mais vidas; no empate, a mais rápida.
    """
    partidas = json.loads(PARTIDAS_HUMANAS.read_text(encoding="utf-8"))
    vitorias = [(nome, p) for nome, p in partidas.items() if p["level"] == fase and p["state"] == "won"]
    if not vitorias:
        return None
    nome, p = max(vitorias, key=lambda np_: (np_[1]["lives"], -np_[1]["frames"]))
    return {
        "partida": nome, "vidas": p["lives"], "estrelas": estrelas_por_vidas(p["lives"]),
        "ouro_final": p["gold"], "minutos": p["frames"] / 3600,
    }


def salvar(resultados: list[Resultado], caminho: Path) -> None:
    caminho.write_text(json.dumps([asdict(r) for r in resultados], indent=2), encoding="utf-8")
