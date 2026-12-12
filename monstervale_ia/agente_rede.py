"""Avalia uma rede treinada pelo critério da decisão 12 do plano.

- Dominada = a gulosa vence com 3★ E a sorteada tira 3★ em ≥ 80% de 100 partidas.
- Robustez: a gulosa nas 10 variantes perturbadas da fase.
- Comparação com a melhor partida humana (vidas, ouro sobrando, minutos).

O arquivo da rede é o do treino: ``{"rede": state_dict, "config": asdict(ConfigPPO)}``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache, partial
from pathlib import Path

import numpy as np
import torch

from monstervale_ia.agentes import Agente, jogar
from monstervale_ia.ambiente import TIPOS_POR_CELULA, AmbienteMonstervale
from monstervale_ia.avaliacao import PADRAO_PONTOS, Resultado, ambiente, avaliar, melhor_humano, so_pontos_diferentes
from monstervale_ia.ppo import criar_rede, escolher
from monstervale_ia.rede import RedePolitica

SEMENTES_SORTEADA = list(range(100))
PERTURBACOES = list(range(10))
MINIMO_TRES_ESTRELAS = 0.80


def modo_da_rede(caminho_ou_estado: str | Path | dict) -> bool:
    """True se a rede é do modo C2 (decidir no surgimento): a última Linear de ``cabeca_chamar`` tem 2 saídas.

    Aceita o caminho do arquivo do treino, o dicionário desse arquivo (``{"rede": ...}``) ou o state_dict.
    """
    dados = caminho_ou_estado
    if isinstance(dados, (str, Path)):
        dados = torch.load(dados, map_location="cpu", weights_only=False)
    estado = dados["rede"] if "rede" in dados else dados
    return int(estado["cabeca_chamar.2.weight"].shape[0]) == 2


def por_ouro_da_rede(caminho: str | Path, explicito: bool | None = None) -> bool:
    """O modo C3 (decidir por ouro) vale para esta rede? A rede C3 tem o mesmo formato da C2, então o modo vem de fora.

    Ordem: o argumento ``explicito`` (flag) manda; senão a chave ``decidir_por_ouro`` da config gravada no .pt;
    senão o ``ambiente.json`` na pasta do arquivo (treino de ``treinar_fase.py``). Só vale em rede C2.
    """
    dados = torch.load(caminho, map_location="cpu", weights_only=False)
    if explicito is not None:
        if explicito and not modo_da_rede(dados):
            raise ValueError(
                f"{caminho} é uma rede do modo antigo (1 saída global): decidir por ouro (C3) exige uma rede C2."
                " Expanda-a antes (ferramentas/expandir_rede.py) ou tire a flag --decidir-por-ouro.")
        return bool(explicito)
    if not modo_da_rede(dados):
        return False
    if "decidir_por_ouro" in dados.get("config", {}):
        return bool(dados["config"]["decidir_por_ouro"])
    ambiente_json = Path(caminho).parent / "ambiente.json"
    if ambiente_json.exists():
        return bool(json.loads(ambiente_json.read_text(encoding="utf-8")).get("decidir_por_ouro", False))
    return False


def pontos_da_rede(caminho: str | Path, explicito: dict | None = None) -> dict:
    """Parâmetros dos pontos de parada por ouro (``ganho_ouro_parada``, ``max_pontos_ouro``, ``intervalo_min_ouro``).

    Resolução chave a chave, como em ``por_ouro_da_rede``: o ``explicito`` (flags; chave ``None`` = não dada) manda;
    senão a config gravada no .pt; senão o ``ambiente.json`` ao lado do arquivo; senão o padrão do ambiente.
    Devolve só o que difere do padrão ({} = ambiente como antes).
    """
    dados = torch.load(caminho, map_location="cpu", weights_only=False)
    fontes = [{k: v for k, v in (explicito or {}).items() if v is not None}, dados.get("config", {})]
    ambiente_json = Path(caminho).parent / "ambiente.json"
    if ambiente_json.exists():
        fontes.append(json.loads(ambiente_json.read_text(encoding="utf-8")))
    final = {}
    for chave in PADRAO_PONTOS:
        for fonte in fontes:
            if chave in fonte:
                final[chave] = fonte[chave]
                break
    return so_pontos_diferentes(final)


def carregar_rede(caminho: str | Path, fase: str) -> RedePolitica:
    """Recria a rede a partir do arquivo salvo no treino (CPU, modo de avaliação)."""
    dados = torch.load(caminho, map_location="cpu", weights_only=False)
    env = AmbienteMonstervale(fase, decidir_no_surgimento=modo_da_rede(dados))
    rede = criar_rede(env, TIPOS_POR_CELULA, **dados["config"].get("rede", {}))
    rede.load_state_dict(dados["rede"])
    return rede.eval()


@lru_cache(maxsize=2)
def _rede_do_processo(caminho: str, fase: str) -> RedePolitica:
    """Carrega a rede uma vez por processo (a fábrica só leva o caminho, nunca a rede)."""
    torch.set_num_threads(1)
    return carregar_rede(caminho, fase)


def criar_agente(caminho: str, fase: str, gulosa: bool) -> Agente:
    rede = _rede_do_processo(caminho, fase)

    def agir(env: AmbienteMonstervale, rng: np.random.Generator) -> int:
        with torch.no_grad():
            return escolher(rede, env._observacao(), env.action_masks(), gulosa, rng)

    return agir


def fabrica_agente(caminho: str | Path, fase: str, gulosa: bool):
    """Fábrica serializável (partial de função de módulo) para ``avaliar`` com processos."""
    return partial(criar_agente, str(caminho), fase, gulosa)


@dataclass
class Veredito:
    dominada: bool
    gulosa_venceu_3_estrelas: bool
    tres_estrelas_sorteada: float
    minimo: float = MINIMO_TRES_ESTRELAS


def criterio_dominada(
    caminho: str | Path, fase: str, processos: int = 1, sementes: list[int] | None = None,
    decidir_por_ouro: bool | None = None, pontos: dict | None = None,
) -> tuple[Resultado, Resultado, Veredito]:
    """Devolve (gulosa, sorteada, veredito). A gulosa joga a semente 0 (é determinística)."""
    modo = modo_da_rede(caminho)
    ouro = por_ouro_da_rede(caminho, decidir_por_ouro)
    pts = pontos_da_rede(caminho, pontos) if ouro else {}
    gulosa = avaliar(fase, "rede gulosa", fabrica_agente(caminho, fase, True), [0], decidir_no_surgimento=modo,
                     decidir_por_ouro=ouro, pontos=pts)
    sorteada = avaliar(
        fase, "rede sorteada", fabrica_agente(caminho, fase, False),
        SEMENTES_SORTEADA if sementes is None else sementes, processos=processos, decidir_no_surgimento=modo,
        decidir_por_ouro=ouro, pontos=pts,
    )
    gulosa_ok = gulosa.tres_estrelas == 1.0
    veredito = Veredito(gulosa_ok and sorteada.tres_estrelas >= MINIMO_TRES_ESTRELAS, gulosa_ok, sorteada.tres_estrelas)
    return gulosa, sorteada, veredito


def robustez_gulosa(
    caminho: str | Path, fase: str, processos: int = 1, perturbacoes: list[int] | None = None,
    decidir_por_ouro: bool | None = None, pontos: dict | None = None,
) -> Resultado:
    ouro = por_ouro_da_rede(caminho, decidir_por_ouro)
    return avaliar(
        fase, "rede gulosa, perturbada", fabrica_agente(caminho, fase, True), [0],
        PERTURBACOES if perturbacoes is None else perturbacoes, processos=processos,
        decidir_no_surgimento=modo_da_rede(caminho), decidir_por_ouro=ouro,
        pontos=pontos_da_rede(caminho, pontos) if ouro else {},
    )


def comparar_com_humano(gulosa: Resultado, fase: str) -> dict | None:
    humano = melhor_humano(fase)
    if humano is None:
        return None
    return {
        "humano": humano,
        "agente": {"vidas": gulosa.vidas_media, "ouro_final": gulosa.ouro_medio, "minutos": gulosa.minutos_medio},
    }


def exportar_partida_gulosa(
    caminho: str | Path, fase: str, destino: Path, agente: Agente | None = None, decidir_por_ouro: bool | None = None,
    pontos: dict | None = None, pontos_resolvidos: dict | None = None,
) -> Path:
    """Joga a gulosa gravando e salva a partida no formato do jogo (para o M7 assistir no Godot).

    No modo C2 as chamadas do meio da onda saem com o tempo real da simulação (as ondas se sobrepõem).
    ``agente`` (só para testes) troca a rede por uma política fabricada, no modo da rede.
    ``pontos_resolvidos`` (já passou por ``pontos_da_rede``; {} = padrão do ambiente) é usado como está, sem
    consultar a config da rede: uma flag igual ao padrão não pode voltar para a config do .pt.
    """
    ouro = por_ouro_da_rede(caminho, decidir_por_ouro)
    if pontos_resolvidos is None:
        pontos_resolvidos = pontos_da_rede(caminho, pontos) if ouro else {}
    env = ambiente(fase, gravar=True, decidir_no_surgimento=modo_da_rede(caminho), decidir_por_ouro=ouro,
                   pontos=pontos_resolvidos if ouro else {})
    jogar(env, agente or criar_agente(str(caminho), fase, True), 0)
    return env.salvar_relatorio(destino)
