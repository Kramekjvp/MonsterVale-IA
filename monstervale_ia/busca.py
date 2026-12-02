"""Etapa D: busca direta no simulador (repetição do plano, avaliação paralela e a busca em si).

Por que funciona: o simulador é determinístico. O mesmo plano dá exatamente a mesma partida, então a nota de
um plano é exata (sem ruído de avaliação) e uma melhora medida uma vez é uma melhora de verdade. Isso permite
uma busca local gulosa, sem recompensas moldadas: só a nota lexicográfica da partida.

A busca é um (1+λ) com reinícios: a cada rodada geram-se λ vizinhos do plano atual (1 a 4 mutações
empilhadas, ver ``plano.py``), avaliam-se em paralelo, e o melhor vizinho vira o atual se não for pior
(movimento lateral permitido, para andar em platôs). Sem melhora por ``paciencia`` rodadas, reinicia de
um ótimo local guardado (ou de uma semente) com uma perturbação forte.

Nota (comparação lexicográfica): venceu, estrelas, vidas, −quadros (tempo), ouro final; para quem perde,
ondas iniciadas, vidas, −quadros. Na busca, o menor número de ações do plano desempata por último.
"""

from __future__ import annotations

import copy
import csv
import functools
import json
import multiprocessing
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from monstervale_ia.ambiente import (
    ACAO_CHAMAR,
    ACAO_ESPERAR,
    CELULAS,
    CLASSES,
    COLUNAS,
    TIPO_MELHORAR,
    AmbienteMonstervale,
    indice_acao,
)
from monstervale_ia.imitacao import Demonstracao, salvar_demos
from monstervale_ia.plano import Contexto, decompor, mutar, validar_plano

# Pontos de decisão densos: o ambiente para a cada +1 de ouro (no mínimo a cada 15 quadros, 0,25 s) e não
# há teto prático de paradas por onda. A rede que clonar a demonstração tem que jogar com os mesmos valores.
PARAMETROS_PADRAO = {"ganho_ouro_parada": 1, "max_pontos_ouro": 200, "intervalo_min_ouro": 15}
TOLERANCIA_QUADROS = 1e-6


@dataclass(frozen=True)
class Resultado:
    estado: str
    estrelas: int
    vidas: int
    ouro: int
    quadros: int
    ondas: int  # ondas iniciadas
    aplicadas: int  # ações do plano que a repetição conseguiu fazer
    pendentes: int  # ações que nunca puderam ser feitas (ouro, ocupação, limite por construção...)


@dataclass
class Repeticao:
    resultado: Resultado
    demo: Demonstracao | None = None
    relatorio: dict | None = None  # JSON da partida com os tempos reais (não ajustados para o Godot)
    env: AmbienteMonstervale | None = None  # com gravar_relatorio: ``env.salvar_relatorio`` grava o JSON do Godot
    roteiro: list[list] | None = None  # com gravar_roteiro: o roteiro de ``roteiro.py`` (quadros absolutos)
    prioridades: int = 0  # cliques de prioridade feitos


def nota_de(r: Resultado) -> tuple:
    """Nota lexicográfica (maior é melhor)."""
    if r.estado == "won":
        return (1, r.estrelas, r.vidas, -r.quadros, r.ouro, 0)
    return (0, 0, r.ondas, r.vidas, -r.quadros, r.ouro)


@functools.cache
def _contexto(fase: str) -> Contexto:
    return Contexto.de_fase(fase)


def criar_ambiente(fase: str, parametros: dict | None = None, gravar: bool = False) -> AmbienteMonstervale:
    return AmbienteMonstervale(
        fase, gravar=gravar, decidir_no_surgimento=True, decidir_por_ouro=True, **(parametros or PARAMETROS_PADRAO))


def _permitida(env: AmbienteMonstervale, acao: int) -> bool:
    """O mesmo que ``env.action_masks()[acao]``, sem montar a máscara inteira (testado contra ela)."""
    sim = env.sim
    if sim.estado != "playing":
        return False
    if acao == ACAO_CHAMAR:
        return sim.pode_chamar_onda()
    if acao == ACAO_ESPERAR:
        return env._meio_de_onda
    if env._acoes_nesta_construcao >= env.max_acoes_por_construcao:
        return False
    tipo, celula = divmod(acao, CELULAS)
    y, x = divmod(celula, COLUNAS)
    if tipo < len(CLASSES):
        return bool(env._liberadas_partida[tipo]) and sim.ouro >= sim.custo_humano(CLASSES[tipo]) and (
            (x, y) in env.mapa.construiveis and sim.humano_em((x, y)) is None)
    humano = sim.humano_em((x, y))
    if humano is None:
        return False
    if tipo == TIPO_MELHORAR:
        return humano.pode_melhorar() and sim.ouro >= humano.custo_melhoria()
    return True


def _indice(a: dict) -> int:
    x, y = a["cell"]
    if a["acao"] == "place":
        return indice_acao(CLASSES.index(a["unit"]), x, y)
    return indice_acao(TIPO_MELHORAR if a["acao"] == "upgrade" else len(CLASSES) + 1, x, y)


def _ciclar_prioridade(env: AmbienteMonstervale, humano, cliques: list) -> None:
    humano.trocar_prioridade()
    cliques.append((len(env.historico), env.quadro, humano.celula[0], humano.celula[1]))
    if env.relatorio is not None:  # o ambiente não gera esse evento: registra como as outras ações
        sim = env.sim
        env.relatorio.acoes.append({
            "time": sim.tempo, "action": "priority", "unit": humano.tipo, "cell": [humano.celula[0], humano.celula[1]],
            "level": humano.nivel, "gold_after": sim.ouro, "wave": sim.ondas_iniciadas()})


def _roteiro_da_partida(env: AmbienteMonstervale, cliques: list[tuple[int, int, int, int]]) -> list[list]:
    """O histórico do ambiente (quadros absolutos) com os cliques de prioridade nos lugares em que foram feitos.

    O roteiro aplica, em cada quadro, as ações na ordem da lista e só então avança 1/60 s; o ambiente também
    age antes de avançar, então o quadro do ambiente é o do roteiro.
    """
    base = env.historico_como_roteiro()  # sem os "esperar": uma linha para cada ação que não é esperar
    posicoes = [i for i, (_, acao) in enumerate(env.historico) if acao != ACAO_ESPERAR]
    assert len(base) == len(posicoes)
    roteiro, c = [], 0
    for posicao, acao in zip(posicoes, base):
        while c < len(cliques) and cliques[c][0] <= posicao:
            roteiro.append([cliques[c][1], "priority", cliques[c][2], cliques[c][3]])
            c += 1
        roteiro.append(acao)
    roteiro.extend([q, "priority", x, y] for _, q, x, y in cliques[c:])
    return roteiro


def repetir_plano(
    fase: str, plano: dict, parametros: dict | None = None, semente: int = 0, gravar_demo: bool = False,
    gravar_relatorio: bool = False, env: AmbienteMonstervale | None = None, gravar_roteiro: bool = False,
) -> Repeticao:
    """Repete o plano no ambiente C3 com pontos densos. Determinística: o mesmo plano dá a mesma partida.

    Como a ``imitacao.demonstracao_humana_c3``, com duas generalizações:
    - cada ação é aplicada no primeiro ponto de decisão em que o instante relativo à chamada da onda dela já
      passou E a máscara permite (senão fica pendente). Com o campo limpo (nada passa o tempo até a próxima
      chamada) todas as ações da onda corrente já valem;
    - a chamada da onda n+1 com a onda n ainda em campo só acontece no primeiro ponto de decisão depois do
      atraso planejado (``plano.atrasos[n+1]``); com ``None`` ela espera o campo limpo e então chama na hora.
    Com ``gravar_demo`` devolve a ``Demonstracao`` (cada passo: observação, máscara, ação); com
    ``gravar_relatorio`` devolve o JSON da partida e o ambiente, que sabe gravar o formato do Godot.

    A ação ``priority`` (um clique do ``cycle_priority``) não é uma ação do ambiente: é aplicada direto na
    simulação, no mesmo esquema de tempo das outras (instante relativo à chamada da onda; sem unidade na célula
    ela fica pendente). Não gasta ouro nem tempo, então não cria ponto de decisão. O relatório do ambiente não
    a conhece, por isso ela é acrescentada a ele; e o recorded_player do jogo não a repete: com ``gravar_roteiro``
    a partida sai como roteiro de quadros absolutos (``executar_roteiro.gd``), que repete exatamente.
    A demonstração (``gravar_demo``) NÃO serve para um plano com prioridade: a rede não tem essa ação.
    """
    ctx = _contexto(fase)
    acoes, atrasos = decompor(plano, ctx)
    if env is None or (gravar_relatorio and not env.gravar):
        env = criar_ambiente(fase, parametros, gravar=gravar_relatorio)
    env.reset(seed=semente)
    sim = env.sim
    grids, globais, mascaras, passos, recompensas = [], [], [], [], []
    feitas = chamadas = proximo = 0
    cliques: list[tuple[int, int, int, int]] = []  # (ações do histórico antes, quadro, x, y) de cada prioridade
    pendentes: list[dict] = []
    quadro_da_onda = [0]  # quadro em que a repetição chamou cada onda; [n] vale para a onda n
    meio_de_onda = terminou = False

    def passo(acao: int) -> None:
        nonlocal terminou, meio_de_onda
        if gravar_demo:
            obs = env._observacao()
            grids.append(obs["grid"]), globais.append(obs["global"]), mascaras.append(env.action_masks())
            passos.append(acao)
        _, r, term, trunc, info = env.step(acao)
        if gravar_demo:
            recompensas.append(r)
        meio_de_onda = bool(info.get("meio_de_onda", False))
        terminou = term or trunc

    def vencida(a: dict) -> bool:
        if a["onda"] == 0 or not meio_de_onda:  # antes da 1ª chamada, ou campo limpo: o tempo não passa
            return True
        return a["rel"] * 60.0 <= env.quadro - quadro_da_onda[a["onda"]] + TOLERANCIA_QUADROS

    while not terminou:
        while proximo < len(acoes) and acoes[proximo]["onda"] <= chamadas:
            pendentes.append(acoes[proximo])
            proximo += 1
        restantes = []
        for a in pendentes:
            if a["acao"] == "priority":
                humano = None if terminou or sim.estado != "playing" or not vencida(a) else sim.humano_em(a["cell"])
                if humano is not None:
                    _ciclar_prioridade(env, humano, cliques)
                    feitas += 1
                else:
                    restantes.append(a)
                continue
            indice = _indice(a)
            if not terminou and vencida(a) and _permitida(env, indice):
                passo(indice)
                feitas += 1
            else:
                restantes.append(a)
        pendentes = restantes
        if terminou:
            break
        if not meio_de_onda and not _permitida(env, ACAO_CHAMAR):
            break  # sem o que fazer (não deve acontecer): a partida fica "playing" e perde na nota
        chamar = _permitida(env, ACAO_CHAMAR) and (
            not meio_de_onda or (
                atrasos[chamadas + 1] is not None
                and env.quadro - quadro_da_onda[chamadas] >= atrasos[chamadas + 1] * 60.0 - TOLERANCIA_QUADROS))
        if chamar:
            quadro_da_onda.append(env.quadro)
            passo(ACAO_CHAMAR)
            chamadas += 1
        else:
            passo(ACAO_ESPERAR)

    resultado = Resultado(
        estado=sim.estado, estrelas=sim.estrelas() if sim.estado == "won" else 0, vidas=sim.vidas, ouro=sim.ouro,
        quadros=env.quadro, ondas=sim.ondas_iniciadas(), aplicadas=feitas,
        pendentes=len(pendentes) + len(acoes) - proximo)
    demo = None
    if gravar_demo:
        demo = Demonstracao(
            arquivo="plano", grid=np.stack(grids), globais=np.stack(globais), mascaras=np.stack(mascaras),
            acoes=np.array(passos, dtype=np.int64), recompensas=np.array(recompensas), estado=sim.estado,
            estrelas=resultado.estrelas, vidas=sim.vidas, feitas=feitas, invalidas=resultado.pendentes,
            resultado_humano=sim.estado, estrelas_humano=resultado.estrelas, vidas_humano=sim.vidas,
            quadros=env.quadro)
    relatorio = copy.deepcopy(env.relatorio.como_dict()) if gravar_relatorio else None
    roteiro = _roteiro_da_partida(env, cliques) if gravar_roteiro else None
    return Repeticao(resultado, demo, relatorio, env if gravar_relatorio else None, roteiro, len(cliques))


# --- Avaliação em paralelo ---------------------------------------------------------------------------------

_trabalhador: dict = {}


def _iniciar_trabalhador(fase: str, parametros: dict) -> None:
    _trabalhador["fase"] = fase
    _trabalhador["env"] = criar_ambiente(fase, parametros)


def _avaliar(plano: dict) -> tuple:
    return nota_de(repetir_plano(_trabalhador["fase"], plano, env=_trabalhador["env"]).resultado)


class Avaliador:
    """Avalia planos em ``processos`` processos (spawn). Com 1 processo roda no próprio processo."""

    def __init__(self, fase: str, parametros: dict, processos: int) -> None:
        self.processos = processos
        if processos > 1:
            contexto = multiprocessing.get_context("spawn")
            self._pool = contexto.Pool(processos, initializer=_iniciar_trabalhador, initargs=(fase, parametros))
        else:
            self._pool = None
            _iniciar_trabalhador(fase, parametros)

    def avaliar(self, planos: list[dict]) -> list[tuple]:
        if self._pool is None:
            return [_avaliar(p) for p in planos]
        return self._pool.map(_avaliar, planos, chunksize=1)

    def fechar(self) -> None:
        if self._pool is not None:
            self._pool.close()
            self._pool.join()

    def __enter__(self) -> "Avaliador":
        return self

    def __exit__(self, *_) -> None:
        self.fechar()


def avaliar_planos(fase: str, planos: list[dict], parametros: dict | None = None, processos: int = 1) -> list[tuple]:
    with Avaliador(fase, parametros or PARAMETROS_PADRAO, processos) as avaliador:
        return avaliador.avaliar(planos)


# --- Busca ---------------------------------------------------------------------------------------------------


def _chave(nota: tuple, plano: dict) -> tuple:
    return nota + (-len(plano["actions"]),)  # a nota, e por último o plano mais enxuto


def _vizinho(plano: dict, rng: np.random.Generator, ctx: Contexto, forca: int | None = None,
             prioridade: bool = True) -> dict:
    n = forca if forca is not None else 1 + min(int(rng.geometric(0.5)) - 1, 3)
    for _ in range(n):
        plano = mutar(plano, rng, ctx, prioridade=prioridade)
    return plano


def exportar(fase: str, plano: dict, parametros: dict, saida: Path) -> tuple[dict, Resultado]:
    """Grava ``melhor_plano.json`` (formato do Godot), ``melhor_plano_busca.json`` (tempos reais, a semente
    para uma nova busca) e ``melhor_demo.pt``. Devolve o plano canônico (o relatório real) e o resultado.

    Plano COM prioridade: o recorded_player do jogo e a rede não têm essa ação. Então não grava
    ``melhor_plano.json`` (que repetiria outra partida) nem ``melhor_demo.pt`` (avisa); grava
    ``melhor_roteiro.json``, no formato de entrada de ``executar_roteiro.gd``, que repete a partida exata."""
    rep = repetir_plano(fase, plano, parametros, gravar_demo=True, gravar_relatorio=True, gravar_roteiro=True)
    saida.mkdir(parents=True, exist_ok=True)
    (saida / "melhor_plano_busca.json").write_text(json.dumps(rep.relatorio, indent=1), encoding="utf-8")
    for nome in ("melhor_plano.json", "melhor_demo.pt", "melhor_roteiro.json"):
        (saida / nome).unlink(missing_ok=True)  # sobras de um melhor anterior de outro tipo
    if rep.prioridades == 0:
        rep.env.salvar_relatorio(saida / "melhor_plano.json")
        salvar_demos([rep.demo], saida / "melhor_demo.pt")
    else:
        roteiro = {"melhor_roteiro": {
            "level": fase, "frames": rep.resultado.quadros + 60, "actions": rep.roteiro,
            "esperado": {"estado": rep.resultado.estado, "vidas": rep.resultado.vidas, "ouro": rep.resultado.ouro,
                         "quadros": rep.resultado.quadros}}}
        (saida / "melhor_roteiro.json").write_text(json.dumps(roteiro), encoding="utf-8")
        warnings.warn(f"o melhor plano usa prioridade ({rep.prioridades} cliques): gravei melhor_roteiro.json "
                      "(executar_roteiro.gd) e não gravei melhor_plano.json nem melhor_demo.pt "
                      "(a rede e o recorded_player não têm a ação)", stacklevel=2)
    return rep.relatorio, rep.resultado


def buscar(
    fase: str, sementes: list[dict], saida: Path | str, minutos: float, processos: int = 1, semente: int = 0,
    parametros: dict | None = None, lote: int | None = None, paciencia: int = 20,
    max_avaliacoes: int | None = None, mostrar=print, prioridade: bool = True,
) -> dict:
    """Busca local com reinícios (ver o texto do módulo). Orçamento: ``minutos`` ou ``max_avaliacoes``."""
    parametros = dict(parametros or PARAMETROS_PADRAO)
    saida = Path(saida)
    saida.mkdir(parents=True, exist_ok=True)
    ctx = _contexto(fase)
    rng = np.random.default_rng(semente)
    lote = lote or max(processos * 3, 4)
    inicio = time.monotonic()
    prazo = inicio + minutos * 60.0
    (saida / "config.json").write_text(json.dumps({
        "fase": fase, "parametros": parametros, "decidir_no_surgimento": True, "decidir_por_ouro": True,
        "semente": semente, "minutos": minutos, "processos": processos, "lote": lote, "paciencia": paciencia,
        "prioridade": prioridade,
    }, indent=1), encoding="utf-8")
    for i, s in enumerate(sementes):
        erros = validar_plano(s, ctx)
        if erros:
            raise ValueError(f"semente {i} inválida: {erros[:3]}")

    arquivo = (saida / "historico.csv").open("w", newline="", encoding="utf-8")
    escritor = csv.writer(arquivo)
    escritor.writerow(["segundos", "avaliacoes", "rodada", "origem", "nota", "venceu", "estrelas", "vidas",
                       "minutos", "ouro", "acoes"])
    estado = {"avaliacoes": 0, "rodada": 0, "melhor": None}

    def registrar(plano: dict, nota: tuple, origem: str) -> None:
        """Novo melhor global: canoniza (relatório real), grava os arquivos e uma linha no histórico."""
        canonico, resultado = exportar(fase, plano, parametros, saida)
        if nota_de(resultado) != nota:
            raise AssertionError(f"a repetição com gravação mudou a nota: {nota_de(resultado)} != {nota}")
        repetido = repetir_plano(fase, canonico, parametros).resultado
        if nota_de(repetido) == nota:
            plano = canonico  # tempos reais: repete idêntico, e é o que a busca passa a mutar
        else:  # não deveria acontecer; se acontecer, o arquivo exportado é o plano que de fato dá a nota
            (saida / "melhor_plano_busca.json").write_text(json.dumps(plano, indent=1), encoding="utf-8")
            repetido = resultado
        estado["melhor"] = (_chave(nota, plano), plano, resultado)
        estado["pendentes"] = repetido.pendentes
        escritor.writerow([f"{time.monotonic() - inicio:.1f}", estado["avaliacoes"], estado["rodada"], origem,
                           json.dumps(nota), int(resultado.estado == "won"), resultado.estrelas, resultado.vidas,
                           f"{resultado.quadros / 3600:.4f}", resultado.ouro, len(plano["actions"])])
        arquivo.flush()
        mostrar(f"[{time.monotonic() - inicio:6.0f}s] {estado['avaliacoes']:6d} aval. {origem}: {resultado.estado} "
                f"{resultado.estrelas}★ {resultado.vidas} vidas {resultado.quadros / 3600:.3f} min ouro {resultado.ouro}")
        return plano

    def acabou() -> bool:
        return time.monotonic() >= prazo or (max_avaliacoes is not None and estado["avaliacoes"] >= max_avaliacoes)

    with Avaliador(fase, parametros, processos) as avaliador:
        notas = avaliador.avaliar(sementes)
        estado["avaliacoes"] += len(sementes)
        ordem = sorted(range(len(sementes)), key=lambda i: _chave(notas[i], sementes[i]), reverse=True)
        arquivo_de_otimos = [(_chave(notas[i], sementes[i]), sementes[i]) for i in ordem]  # reinícios
        melhor_i = ordem[0]
        atual = registrar(sementes[melhor_i], notas[melhor_i], "semente")
        chave_atual = estado["melhor"][0]
        sem_melhora = 0

        while not acabou():
            estado["rodada"] += 1
            candidatos = [_vizinho(atual, rng, ctx, prioridade=prioridade) for _ in range(lote)]
            notas = avaliador.avaliar(candidatos)
            estado["avaliacoes"] += len(candidatos)
            chaves = [_chave(n, c) for n, c in zip(notas, candidatos)]
            i = max(range(len(candidatos)), key=lambda k: (chaves[k], -k))
            if chaves[i] > estado["melhor"][0]:
                atual = registrar(candidatos[i], notas[i], "vizinho")
                chave_atual, sem_melhora = estado["melhor"][0], 0
            elif chaves[i] >= chave_atual:
                atual, chave_atual = candidatos[i], chaves[i]  # movimento lateral
                sem_melhora += 1
            else:
                sem_melhora += 1
            if sem_melhora >= paciencia and not acabou():
                arquivo_de_otimos.append((chave_atual, atual))
                base = arquivo_de_otimos[int(rng.integers(min(len(arquivo_de_otimos), 5)))][1] if rng.random() < 0.7 \
                    else estado["melhor"][1]
                atual = _vizinho(base, rng, ctx, forca=int(rng.integers(4, 9)), prioridade=prioridade)
                chave_atual = _chave(avaliador.avaliar([atual])[0], atual)
                estado["avaliacoes"] += 1
                sem_melhora = 0
                arquivo_de_otimos.sort(key=lambda t: t[0], reverse=True)
                del arquivo_de_otimos[20:]
    arquivo.close()

    chave, plano, resultado = estado["melhor"]
    segundos = time.monotonic() - inicio
    resumo = {
        "nota": nota_de(resultado), "estado": resultado.estado, "estrelas": resultado.estrelas,
        "vidas": resultado.vidas, "minutos_de_jogo": resultado.quadros / 3600, "ouro": resultado.ouro,
        "avaliacoes": estado["avaliacoes"], "rodadas": estado["rodada"], "segundos": segundos,
        "avaliacoes_por_minuto": estado["avaliacoes"] / max(segundos / 60.0, 1e-9),
        "prioridade": prioridade, "cliques_prioridade": sum(a["action"] == "priority" for a in plano["actions"]),
        "pendentes": estado["pendentes"],  # do plano exportado (o canônico), que é o que se repete
        "resultado": {**asdict(resultado), "pendentes": estado["pendentes"]},
    }
    (saida / "resumo.json").write_text(json.dumps(resumo, indent=1), encoding="utf-8")
    return resumo
