"""PPO com máscara de ações, escrito do zero no estilo CleanRL (decisões 8 e 9).

O ciclo de treino, repetido até acabar o orçamento de passos:

1. COLETA: N ambientes jogam T passos cada com a política atual, guardando
   estado, máscara, ação, log-probabilidade, valor estimado e recompensa.
2. VANTAGEM (GAE): para cada passo, "quão melhor que o esperado" foi a ação:
       δ_t = r_t + γ·V(s_{t+1}) − V(s_t)
       A_t = δ_t + γ·λ·A_{t+1}
   γ (gamma) desconta o futuro; λ (lambda) troca viés por variância.
3. ATUALIZAÇÃO: algumas épocas de descida do gradiente em minilotes, com a
   perda do PPO:
       razão = π_novo(a|s) / π_velho(a|s)
       L_política = −mín(razão·A, recorte(razão, 1−ε, 1+ε)·A)
   O recorte (clip) impede a política de mudar demais de uma vez: é a "trava"
   que torna o PPO estável. Somam-se a perda do valor (erro quadrático contra
   o retorno) e um bônus de entropia (incentivo a continuar explorando).

Referência para conferir número por número:
https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo.py
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import time
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from multiprocessing.connection import wait
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from torch import nn

from monstervale_ia.rede import NOTA_PROIBIDA, RedePolitica
from monstervale_ia.trabalhador import PREFIXO_COLOCOU, chave_final, trabalhador


@dataclass
class ConfigPPO:
    total_passos: int = 200_000  # passos de decisão somados em todos os ambientes
    n_ambientes: int = 8
    passos_por_coleta: int = 128  # T: passos de cada ambiente antes de cada atualização
    taxa_aprendizado: float = 2.5e-4
    anelar_taxa: bool = True  # a taxa cai linearmente até 0 no fim do treino
    gamma: float = 0.99
    lambda_gae: float = 0.95
    epocas: int = 4
    minilotes: int = 4
    recorte: float = 0.2  # ε do PPO
    coef_entropia: float = 0.01
    coef_valor: float = 0.5
    norma_max_gradiente: float = 0.5
    semente: int = 1
    assincrono: bool = False  # ambientes em processos separados (use no desktop)
    tempo_inicializacao: float = 300.0  # segundos para cada processo de ambiente ficar pronto (assíncrono)
    dispositivo: str = "auto"  # "auto", "cpu" ou "cuda"
    pasta: str = "resultados/treinos/teste"
    avaliar_a_cada: int = 0  # atualizações entre avaliações (0 = nunca)
    salvar_a_cada: int = 0  # atualizações entre checkpoints (0 = só no fim)
    retomar: bool = False  # continua de pasta/checkpoint.pt, se existir
    # métrica (maior = melhor) da linha de registro que grava melhor_rede.pt, ex. "janela/tres_estrelas"
    # ou "avaliacao/retorno"; sem barra ("retorno") vale como "avaliacao/retorno"
    chave_melhor: str | None = None
    # {métrica da linha: mínimo}: com portão, melhor_rede.pt só é gravada (e o melhor só atualizado) quando TODAS
    # as métricas estão na linha, são finitas e ≥ mínimo. Vazio = sem portão (retomar treinos antigos é seguro).
    portao_melhor: dict = field(default_factory=dict)
    janela_partidas: int = 200  # últimas K partidas do treino (política sorteada) para janela/*
    criterio_parada: dict = field(default_factory=dict)  # {métrica: mínimo}: todas atingidas = para o treino
    rede_inicial: str | None = None  # rede.pt/melhor_rede.pt de onde partir (ignorado ao retomar)
    rede: dict = field(default_factory=dict)  # argumentos extras de RedePolitica
    # Bônus de novidade por contagem: recompensa intrínseca β/√N[composição] a cada chamada de onda, onde N conta
    # quantas vezes a composição do exército (info["composicao"]) já enfrentou uma onda. β decai linearmente de
    # bonus_novidade (β0) a 0 até a fração bonus_novidade_ate do total de passos. 0 = desligado.
    bonus_novidade: float = 0.0
    bonus_novidade_ate: float = 0.5
    # Perda auxiliar de imitação (para o PPO não esquecer o que a imitação ensinou): em cada minilote soma
    # coef × entropia cruzada da ação humana num minilote de demonstrações. O coef decai linearmente a 0 até a
    # fração imitacao_ate do total de passos. 0 = desligado. demos_imitacao: caminho de um arquivo salvo por
    # imitacao.salvar_demos, ou {"fase": ..., "estrelas_minimas": K} (repete as partidas humanas ao começar).
    coef_imitacao: float = 0.0
    imitacao_ate: float = 0.5
    demos_imitacao: str | dict | None = None

    @property
    def tamanho_lote(self) -> int:
        return self.n_ambientes * self.passos_por_coleta

    @property
    def atualizacoes(self) -> int:
        return max(1, self.total_passos // self.tamanho_lote)


MINILOTE_IMITACAO = 64  # demonstrações por minilote do PPO na perda auxiliar


def perda_imitacao(rede, grid, glob, mascara, acao) -> tuple[torch.Tensor, torch.Tensor]:
    """Entropia cruzada da ação humana sobre os logits mascarados (os mesmos da política do PPO) e a acurácia."""
    dist, _ = rede.distribuicao(grid, glob, mascara)
    perda = -dist.log_prob(acao).mean()
    acuracia = (dist.logits.argmax(-1) == acao).float().mean()
    return perda, acuracia


def escolher_dispositivo(nome: str) -> torch.device:
    if nome == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(nome)


def _tensores(obs: dict, disp: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.as_tensor(obs["grid"], dtype=torch.float32, device=disp),
        torch.as_tensor(obs["global"], dtype=torch.float32, device=disp),
    )


def criar_rede(env: gym.Env, tipos_por_celula: int, **kwargs) -> RedePolitica:
    espaco = env.observation_space
    _, altura, largura = espaco["grid"].shape
    # ações globais (chamar onda, esperar...) = o que sobra depois das ações por célula
    kwargs.setdefault("acoes_globais", env.action_space.n - tipos_por_celula * altura * largura)
    return RedePolitica(
        canais_grid=espaco["grid"].shape[0],
        tamanho_global=espaco["global"].shape[0],
        tipos_por_celula=tipos_por_celula,
        **kwargs,
    )


def vantagens_gae(
    recompensas: np.ndarray, valores: np.ndarray, terminados: np.ndarray,
    valor_seguinte: np.ndarray, gamma: float, lambd: float,
) -> tuple[np.ndarray, np.ndarray]:
    """GAE. Arrays [T, N]; terminados[t] = a partida acabou NO passo t.

    Devolve (vantagens, retornos), com retornos = vantagens + valores (o alvo do valor).
    """
    t_total = recompensas.shape[0]
    vantagens = np.zeros_like(recompensas)
    ultima = np.zeros(recompensas.shape[1], dtype=np.float32)
    for t in reversed(range(t_total)):
        proximo_valor = valor_seguinte if t == t_total - 1 else valores[t + 1]
        continua = 1.0 - terminados[t]  # partida acabou: não há futuro para descontar
        delta = recompensas[t] + gamma * proximo_valor * continua - valores[t]
        ultima = delta + gamma * lambd * continua * ultima
        vantagens[t] = ultima
    return vantagens, vantagens + valores


class ContadorNovidade:
    """Contagem global de composições de exército vistas e o bônus β/√N (processo principal).

    Os descritores negativos (-1: sem chamada de onda, ou ambiente sem composição) nunca contam
    nem recebem bônus.
    """

    def __init__(self, beta0: float, ate: float, total_passos: int) -> None:
        self.beta0 = beta0
        self.passos_ate_zero = ate * total_passos
        self.contagens: dict[int, int] = {}

    def beta(self, passo_global: int) -> float:
        if self.passos_ate_zero <= 0:
            return 0.0
        return self.beta0 * max(0.0, 1.0 - passo_global / self.passos_ate_zero)

    def bonificar(self, descritor: int, beta: float) -> float:
        """Conta mais uma vez o descritor e devolve o bônus β/√N (0 para descritor negativo)."""
        if descritor < 0:
            return 0.0
        n = self.contagens.get(descritor, 0) + 1
        self.contagens[descritor] = n
        return beta / math.sqrt(n)

    def estado(self) -> dict[int, int]:
        return dict(self.contagens)

    def carregar(self, estado: dict | None) -> None:
        """Checkpoints antigos (sem contador) passam None e começam vazios."""
        self.contagens = {int(k): int(v) for k, v in (estado or {}).items()}


class ColetorAssincrono:
    """Um processo por ambiente; cada ambiente anda no seu ritmo (sem passo travado).

    Um passo "chamar onda" roda milhares de quadros; um passo de construir é instantâneo.
    Num vetor travado (AsyncVectorEnv) todos esperam o mais lento. Aqui, quem fica pronto
    é atendido (inferência em lote só dos prontos) e já recebe a próxima ação. Cada
    ambiente faz exatamente T passos por coleta; quem termina antes espera parado, com a
    última observação guardada (serve de s_{T} para o GAE). A rede não muda durante a
    coleta, então continua on-policy.
    """

    def __init__(
        self, fabrica_env: Callable[[], gym.Env], n: int, semente: int, tempo_inicializacao: float = 300.0,
    ) -> None:
        self.n = n
        self.conexoes: list = []
        self.processos: list = []
        self.diagnosticos: list[dict] = []
        try:
            ctx = mp.get_context("spawn")
            for i in range(n):
                pai, filho = ctx.Pipe()
                processo = ctx.Process(target=trabalhador, args=(filho, fabrica_env, semente + i), daemon=True)
                processo.start()
                filho.close()
                self.conexoes.append(pai)
                self.processos.append(processo)
            # handshake: cada filho manda "pronto" depois de criar o ambiente; sem isso, falha em vez de travar
            prazo = time.monotonic() + tempo_inicializacao
            iniciais = []
            for i in range(n):
                msg = self._receber(i, prazo, "na inicialização")
                if msg[0] != "pronto":
                    raise RuntimeError(f"ambiente {i}: handshake inesperado: {msg[0]!r}")
                self.diagnosticos.append(msg[1])
                iniciais.append((msg[2], msg[3]))
        except BaseException:
            self.fechar()
            raise
        self.grid = np.stack([o["grid"] for o, _ in iniciais]).astype(np.float32)
        self.glob = np.stack([o["global"] for o, _ in iniciais]).astype(np.float32)
        self.mascara = np.stack([m for _, m in iniciais])
        self.retorno_corrente = np.zeros(n)
        self.passos_corrente = np.zeros(n, dtype=int)

    def _morreu(self, i: int, quando: str, causa: BaseException | None = None) -> RuntimeError:
        processo = self.processos[i]
        processo.join(timeout=2)
        erro = RuntimeError(
            f"o processo do ambiente {i} (pid {processo.pid}) morreu {quando}, código de saída {processo.exitcode}"
            " (se foi na importação do torch, falta memória commit do Windows)"
        )
        erro.__cause__ = causa
        return erro

    def _receber(self, i: int, prazo: float | None = None, quando: str = "durante a coleta"):
        """Recebe do ambiente i; nunca espera para sempre por um filho morto."""
        conexao, processo = self.conexoes[i], self.processos[i]
        while True:
            try:
                if conexao.poll(0.2):
                    return self._interpretar(i, conexao.recv(), quando)
            except (EOFError, ConnectionError, OSError) as e:
                raise self._morreu(i, quando, e) from e
            if not processo.is_alive() and not conexao.poll(0):
                raise self._morreu(i, quando)
            if prazo is not None and time.monotonic() > prazo:
                raise TimeoutError(f"o ambiente {i} não ficou pronto a tempo {quando} (pid {processo.pid})")

    def _interpretar(self, i: int, msg, quando: str):
        if len(msg) == 2 and isinstance(msg[0], str) and msg[0] == "erro":
            raise RuntimeError(f"erro no processo do ambiente {i} {quando}:\n{msg[1]}")
        return msg

    def coletar(
        self, rede, T, grids, globais, mascaras, acoes, logprobs, recompensas, terminados, valores, disp,
        chamadas=None,
    ):
        """Enche os buffers [T, N]. Devolve as partidas que acabaram durante a coleta.

        chamadas [T, N] (opcional, int): composição do exército se o passo foi "chamar onda", senão -1.
        Com ele, cada partida devolvida ganha "_env" e "_t" (onde terminou), para o bônus de novidade.
        """
        contador = np.zeros(self.n, dtype=int)
        prontos = list(range(self.n))
        pendentes: dict = {}
        partidas: list[dict] = []
        while True:
            if prontos:
                idx = np.array(prontos)
                grid, glob = _tensores({"grid": self.grid[idx], "global": self.glob[idx]}, disp)
                mascara = torch.as_tensor(self.mascara[idx], device=disp)
                with torch.no_grad():
                    dist, valor = rede.distribuicao(grid, glob, mascara)
                    acao = dist.sample()
                ts = torch.as_tensor(contador[idx], device=disp)
                ix = torch.as_tensor(idx, device=disp)
                grids[ts, ix], globais[ts, ix], mascaras[ts, ix] = grid, glob, mascara
                acoes[ts, ix], logprobs[ts, ix] = acao, dist.log_prob(acao)
                valores[contador[idx], idx] = valor.cpu().numpy()
                for i, a in zip(idx, acao.cpu().numpy()):
                    self.conexoes[i].send(("passo", int(a)))
                    pendentes[self.conexoes[i]] = int(i)
                prontos = []
            if not pendentes:
                break
            prontas = wait(list(pendentes), timeout=1.0)
            if not prontas:  # ninguém respondeu: confere se algum filho morreu em silêncio
                for i in pendentes.values():
                    if not self.processos[i].is_alive():
                        raise self._morreu(i, "durante a coleta")
            for conexao in prontas:
                i = pendentes.pop(conexao)
                obs, mascara_i, r, term, trunc, info_final, composicao = self._receber(i)
                t = contador[i]
                fim = term or trunc
                recompensas[t, i], terminados[t, i] = r, fim
                if chamadas is not None:
                    chamadas[t, i] = composicao
                self.grid[i], self.glob[i], self.mascara[i] = obs["grid"], obs["global"], mascara_i
                self.retorno_corrente[i] += r
                self.passos_corrente[i] += 1
                if fim:
                    partida = {"retorno": float(self.retorno_corrente[i]), "passos": int(self.passos_corrente[i])}
                    partida.update(info_final or {})
                    if chamadas is not None:
                        partida.update({"_env": int(i), "_t": int(t)})
                    partidas.append(partida)
                    self.retorno_corrente[i] = 0.0
                    self.passos_corrente[i] = 0
                contador[i] += 1
                if contador[i] < T:
                    prontos.append(i)
        return partidas

    def observacao_atual(self, disp):
        return _tensores({"grid": self.grid, "global": self.glob}, disp)

    def fechar(self) -> None:
        for c in self.conexoes:
            try:
                c.send(("fechar", None))
            except Exception:
                pass
        for p in self.processos:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()
                p.join(timeout=5)
        for c in self.conexoes:
            try:
                c.close()
            except Exception:
                pass
        self.conexoes, self.processos = [], []


class Registro:
    """Escreve métricas no TensorBoard e num CSV simples."""

    def __init__(self, pasta: Path, anexar: bool = False) -> None:
        from torch.utils.tensorboard import SummaryWriter

        self.escritor = SummaryWriter(str(pasta))
        arquivo = pasta / "metricas.csv"
        novo = not anexar or not arquivo.exists() or arquivo.stat().st_size == 0
        self.csv = arquivo.open("a" if anexar else "w", encoding="utf-8")  # retomar anexa, não apaga o histórico
        if novo:
            self.csv.write("passo,nome,valor\n")

    def __call__(self, nome: str, valor: float, passo: int) -> None:
        self.escritor.add_scalar(nome, valor, passo)
        self.csv.write(f"{passo},{nome},{valor}\n")

    def descarregar(self) -> None:
        """Grava o CSV em disco já (senão ele só é descarregado a cada ~8 KB)."""
        self.csv.flush()

    def fechar(self) -> None:
        self.escritor.close()
        self.csv.close()


def selecionar_para_janela(partidas: list[dict]) -> list[dict]:
    """Só as partidas completas e SEM classe bloqueada contam para a janela, o critério de parada e a melhor rede.

    Partidas tardias (que começaram de um instantâneo, ``inicio_tardio``) ficam de fora: valem
    só para as métricas ``tardia/*``.
    """
    return [p for p in partidas if not p.get("bloqueio", 0.0) and not p.get("inicio_tardio", 0.0)]


# Chaves do info que descrevem COMO a partida começou; não viram a média ``partida/<chave>``.
CHAVES_DE_INICIO = ("inicio_tardio", "onda_inicial")


def metricas_tardias(partidas: list[dict]) -> dict[str, float]:
    """tardia/partidas, tardia/vitorias e tardia/onda das partidas que começaram de um instantâneo (vazio se não houver)."""
    tardias = [p for p in partidas if p.get("inicio_tardio", 0.0)]
    if not tardias:
        return {}
    return {
        "tardia/partidas": float(len(tardias)),
        "tardia/vitorias": float(np.mean([p.get("estrelas", 0.0) >= 1 for p in tardias])),
        "tardia/onda": float(np.mean([p["onda"] for p in tardias if "onda" in p])),
    }


def _salvar_checkpoint(
    pasta: Path, rede, otimizador, atualizacao: int, passo_global: int, melhor, config, janela=(), novidade=None
) -> None:
    estado = {
        "rede": rede.state_dict(), "otimizador": otimizador.state_dict(),
        "atualizacao": atualizacao, "passo_global": passo_global, "melhor": melhor, "janela": list(janela),
        "novidade": dict(novidade or {}),
        "rng_numpy": np.random.get_state(), "rng_torch": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "config": asdict(config),
    }
    temporario = pasta / "checkpoint.tmp"
    torch.save(estado, temporario)
    os.replace(temporario, pasta / "checkpoint.pt")  # troca atômica: queda no meio não corrompe


def treinar(
    fabrica_env: Callable[[], gym.Env],
    tipos_por_celula: int,
    config: ConfigPPO,
    avaliacao: Callable[[RedePolitica, int], dict] | None = None,
    retomar: bool = False,
) -> tuple[RedePolitica, list[dict]]:
    """Treina uma política e devolve (rede, histórico de atualizações).

    Com retomar=True (ou config.retomar) e um checkpoint.pt na pasta, continua dali.
    """
    pasta = Path(config.pasta)
    pasta.mkdir(parents=True, exist_ok=True)
    (pasta / "config.json").write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")
    caminho_checkpoint = pasta / "checkpoint.pt"
    checkpoint = None
    if (retomar or config.retomar) and caminho_checkpoint.exists():
        checkpoint = torch.load(caminho_checkpoint, map_location="cpu", weights_only=False)
        salva = checkpoint["config"]
        diferentes = [
            f"{c}: salvo {salva[c]} x atual {getattr(config, c)}"
            for c in ("total_passos", "n_ambientes", "passos_por_coleta")
            if salva[c] != getattr(config, c)
        ]
        if diferentes:
            raise ValueError("não dá para retomar com a config diferente do checkpoint (" + "; ".join(diferentes) + ")")

    np.random.seed(config.semente)
    torch.manual_seed(config.semente)
    disp = escolher_dispositivo(config.dispositivo)
    T, N = config.passos_por_coleta, config.n_ambientes
    atualizacao_inicial = checkpoint["atualizacao"] if checkpoint else 0
    # Ao retomar, os ambientes recomeçam com sementes novas (não repetem as partidas do início).
    semente_envs = config.semente + 1000 * atualizacao_inicial

    registro = Registro(pasta, anexar=checkpoint is not None)
    coletor = envs = None
    try:
        if config.assincrono:
            amostra = fabrica_env()
            espaco, n_acoes = amostra.observation_space, amostra.action_space.n
            rede = criar_rede(amostra, tipos_por_celula, **config.rede).to(disp)
            amostra.close()
        else:
            # SAME_STEP: quando uma partida acaba, o próprio step já devolve o início da próxima.
            envs = gym.vector.SyncVectorEnv([fabrica_env] * N, autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)
            espaco, n_acoes = envs.single_observation_space, envs.single_action_space.n
            rede = criar_rede(envs.envs[0], tipos_por_celula, **config.rede).to(disp)
        if config.rede_inicial and checkpoint is None:
            _carregar_rede_inicial(rede, config)
        otimizador = torch.optim.Adam(rede.parameters(), lr=config.taxa_aprendizado, eps=1e-5)

        novidade = ContadorNovidade(config.bonus_novidade, config.bonus_novidade_ate, config.total_passos)
        demos = gerador_demos = None
        if config.coef_imitacao > 0:
            if config.demos_imitacao is None:
                raise ValueError("coef_imitacao > 0 exige demos_imitacao")
            from monstervale_ia.imitacao import tensores_das_demos  # aqui dentro: imitacao importa este módulo

            demos = tensores_das_demos(config.demos_imitacao, config.gamma, disp)
            # gerador próprio: o sorteio dos minilotes de demos não mexe no RNG global do treino
            gerador_demos = torch.Generator().manual_seed(config.semente + 7919 * (atualizacao_inicial + 1))
        passo_global = 0
        janela: deque = deque(maxlen=max(1, config.janela_partidas))  # últimas partidas terminadas
        melhor = None  # melhor valor de config.chave_melhor visto na avaliação
        if checkpoint:
            rede.load_state_dict(checkpoint["rede"])
            otimizador.load_state_dict(checkpoint["otimizador"])
            passo_global, melhor = checkpoint["passo_global"], checkpoint["melhor"]
            janela.extend(checkpoint.get("janela", []))
            novidade.carregar(checkpoint.get("novidade"))
            np.random.set_state(checkpoint["rng_numpy"])
            torch.set_rng_state(checkpoint["rng_torch"])
            if checkpoint["rng_cuda"] is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(checkpoint["rng_cuda"])

        grids = torch.zeros((T, N, *espaco["grid"].shape), device=disp)
        globais = torch.zeros((T, N, *espaco["global"].shape), device=disp)
        mascaras = torch.zeros((T, N, n_acoes), dtype=torch.bool, device=disp)
        acoes = torch.zeros((T, N), dtype=torch.long, device=disp)
        logprobs = torch.zeros((T, N), device=disp)
        recompensas = np.zeros((T, N), dtype=np.float32)
        terminados = np.zeros((T, N), dtype=np.float32)
        valores = np.zeros((T, N), dtype=np.float32)
        chamadas = np.full((T, N), -1, dtype=np.int64)  # composição na chamada de onda, -1 nos outros passos
        retorno_intrinseco = np.zeros(N)  # bônus acumulado da partida em andamento de cada ambiente

        if config.assincrono:
            coletor = ColetorAssincrono(fabrica_env, N, semente_envs, config.tempo_inicializacao)
        else:
            obs, _ = envs.reset(seed=semente_envs)
            grid, glob = _tensores(obs, disp)
            mascara = torch.as_tensor(np.stack(envs.call("action_masks")), device=disp)
            retorno_corrente = np.zeros(N)
            passos_corrente = np.zeros(N, dtype=int)
        passo_inicial = passo_global
        ultima = None  # atualização em que o treino parou antes do fim
        inicio = time.time()
        historico: list[dict] = []
        partidas_recentes: list[dict] = []

        for atualizacao in range(atualizacao_inicial + 1, config.atualizacoes + 1):
            if config.anelar_taxa:
                fracao = 1.0 - (atualizacao - 1) / config.atualizacoes
                otimizador.param_groups[0]["lr"] = fracao * config.taxa_aprendizado

            # 1. COLETA ---------------------------------------------------------------
            beta = novidade.beta(passo_global)  # fixo durante a coleta, pelo passo em que ela começa
            coef_im = 0.0
            if demos is not None and config.imitacao_ate > 0:  # decai linear a 0 em imitacao_ate × total_passos
                coef_im = config.coef_imitacao * max(0.0, 1.0 - passo_global / (config.imitacao_ate * config.total_passos))
            perdas_im, acuracias_im = [], []
            chamadas[:] = -1
            partidas_novas: list[dict] = []
            if config.assincrono:
                partidas_novas += coletor.coletar(
                    rede, T, grids, globais, mascaras, acoes, logprobs, recompensas, terminados, valores, disp,
                    chamadas,
                )
                passo_global += N * T
                grid, glob = coletor.observacao_atual(disp)
            else:
                for t in range(T):
                    passo_global += N
                    grids[t], globais[t], mascaras[t] = grid, glob, mascara
                    with torch.no_grad():
                        dist, valor = rede.distribuicao(grid, glob, mascara)
                        acao = dist.sample()
                    acoes[t], logprobs[t] = acao, dist.log_prob(acao)
                    valores[t] = valor.cpu().numpy()

                    obs, r, term, trunc, info = envs.step(acao.cpu().numpy())
                    fim = np.logical_or(term, trunc)
                    recompensas[t], terminados[t] = r, fim
                    chamadas[t] = [getattr(getattr(e, "unwrapped", e), "composicao_chamada", -1) for e in envs.envs]
                    retorno_corrente += r
                    passos_corrente += 1
                    for i in np.flatnonzero(fim):
                        partida = {"retorno": float(retorno_corrente[i]), "passos": int(passos_corrente[i]),
                                   "_env": int(i), "_t": t}
                        final = info.get("final_info", {})
                        for chave in final:
                            if chave_final(chave) and final.get(f"_{chave}", np.ones(N, bool))[i]:
                                partida[chave] = float(final[chave][i])
                        partidas_novas.append(partida)
                        retorno_corrente[i] = 0.0
                        passos_corrente[i] = 0
                    grid, glob = _tensores(obs, disp)
                    mascara = torch.as_tensor(np.stack(envs.call("action_masks")), device=disp)

            # 1b. BÔNUS DE NOVIDADE: só o GAE vê; o retorno da partida continua sendo o do jogo.
            # Ordem determinística (t, depois ambiente), mesmo no assíncrono.
            recompensas_gae = recompensas
            bonus_medio = None
            if config.bonus_novidade > 0:
                bonus = np.zeros((T, N), dtype=np.float32)
                por_fim = {(p["_env"], p["_t"]): p for p in partidas_novas}
                for t in range(T):
                    for i in range(N):
                        bonus[t, i] = novidade.bonificar(int(chamadas[t, i]), beta)
                        retorno_intrinseco[i] += bonus[t, i]
                        if terminados[t, i]:
                            por_fim[(i, t)]["retorno_intrinseco"] = float(retorno_intrinseco[i])
                            retorno_intrinseco[i] = 0.0
                recompensas_gae = recompensas + bonus
                com_chamada = chamadas >= 0
                if com_chamada.any():
                    bonus_medio = float(bonus[com_chamada].mean())
            for p in partidas_novas:
                p.pop("_env"), p.pop("_t")
            partidas_recentes += partidas_novas

            # 2. VANTAGEM (GAE) ---------------------------------------------------------
            with torch.no_grad():
                _, valor_seguinte = rede(grid, glob)
            vantagens, retornos = vantagens_gae(
                recompensas_gae, valores, terminados, valor_seguinte.cpu().numpy(), config.gamma, config.lambda_gae
            )

            # 3. ATUALIZAÇÃO ---------------------------------------------------------------
            b_grid, b_glob = grids.reshape(-1, *grids.shape[2:]), globais.reshape(-1, *globais.shape[2:])
            b_mascara, b_acao, b_logp = mascaras.reshape(-1, n_acoes), acoes.reshape(-1), logprobs.reshape(-1)
            b_vant = torch.as_tensor(vantagens.reshape(-1), device=disp)
            b_ret = torch.as_tensor(retornos.reshape(-1), device=disp)
            tamanho_minilote = config.tamanho_lote // config.minilotes
            fracoes_recortadas, kls = [], []
            for _ in range(config.epocas):
                ordem = torch.randperm(config.tamanho_lote, device=disp)
                for inicio_ml in range(0, config.tamanho_lote, tamanho_minilote):
                    ml = ordem[inicio_ml:inicio_ml + tamanho_minilote]
                    dist, valor = rede.distribuicao(b_grid[ml], b_glob[ml], b_mascara[ml])
                    logp_novo = dist.log_prob(b_acao[ml])
                    log_razao = logp_novo - b_logp[ml]
                    razao = log_razao.exp()
                    with torch.no_grad():
                        kls.append(((razao - 1) - log_razao).mean().item())  # KL aproximado
                        fracoes_recortadas.append(((razao - 1).abs() > config.recorte).float().mean().item())

                    vant = b_vant[ml]
                    vant = (vant - vant.mean()) / (vant.std() + 1e-8)  # normalizar estabiliza o passo
                    perda_politica = torch.max(
                        -vant * razao, -vant * torch.clamp(razao, 1 - config.recorte, 1 + config.recorte)
                    ).mean()
                    perda_valor = 0.5 * ((valor - b_ret[ml]) ** 2).mean()
                    entropia = _entropia_mascarada(dist, b_mascara[ml]).mean()
                    perda = perda_politica - config.coef_entropia * entropia + config.coef_valor * perda_valor
                    if coef_im > 0:
                        n_demos = demos[0].shape[0]
                        d = torch.randint(n_demos, (min(MINILOTE_IMITACAO, n_demos),), generator=gerador_demos).to(disp)
                        perda_im, acuracia_im = perda_imitacao(rede, demos[0][d], demos[1][d], demos[2][d], demos[3][d])
                        perda = perda + coef_im * perda_im
                        perdas_im.append(perda_im.item())
                        acuracias_im.append(acuracia_im.item())

                    otimizador.zero_grad()
                    perda.backward()
                    nn.utils.clip_grad_norm_(rede.parameters(), config.norma_max_gradiente)
                    otimizador.step()

            # Registro ------------------------------------------------------------------
            var_ret = np.var(retornos)
            variancia_explicada = np.nan if var_ret == 0 else 1 - np.var(retornos - valores) / var_ret
            linha = {
                "atualizacao": atualizacao, "passo": passo_global,
                "passos_por_segundo": (passo_global - passo_inicial) / (time.time() - inicio),
                "perda_politica": perda_politica.item(), "perda_valor": perda_valor.item(),
                "entropia": entropia.item(), "kl": float(np.mean(kls)),
                "fracao_recortada": float(np.mean(fracoes_recortadas)),
                "variancia_explicada": float(variancia_explicada),
                "taxa": otimizador.param_groups[0]["lr"],
            }
            if config.bonus_novidade > 0:
                linha["novidade/beta"] = beta
                linha["novidade/descritores"] = float(len(novidade.contagens))
                if bonus_medio is not None:
                    linha["novidade/bonus_medio"] = bonus_medio
            if demos is not None:
                linha["imitacao/coef"] = coef_im
                if perdas_im:
                    linha["imitacao/perda"] = float(np.mean(perdas_im))
                    linha["imitacao/acuracia"] = float(np.mean(acuracias_im))
            janela.extend(selecionar_para_janela(partidas_recentes))
            if len(janela) == janela.maxlen and all("estrelas" in p for p in janela):
                linha["janela/tres_estrelas"] = float(np.mean([p["estrelas"] == 3 for p in janela]))
                linha["janela/vitorias"] = float(np.mean([p["estrelas"] >= 1 for p in janela]))
            linha.update(metricas_tardias(partidas_recentes))
            # partida/* e livre/*: só partidas completas (as tardias têm o próprio tardia/*)
            completas = [p for p in partidas_recentes if not p.get("inicio_tardio", 0.0)]
            if completas:
                linha["partidas"] = len(completas)
                for chave in dict.fromkeys(c for p in completas for c in p if c not in CHAVES_DE_INICIO):
                    linha[f"partida/{chave}"] = float(np.mean([p[chave] for p in completas if chave in p]))
            if partidas_recentes:
                livres = selecionar_para_janela(partidas_recentes)
                for chave in dict.fromkeys(c for p in livres for c in p if c.startswith(PREFIXO_COLOCOU)):
                    linha[f"livre/{chave}"] = float(np.mean([p[chave] for p in livres if chave in p]))
                partidas_recentes = []
            melhorou = False
            if avaliacao and config.avaliar_a_cada and atualizacao % config.avaliar_a_cada == 0:
                for chave, valor_av in avaliacao(rede, passo_global).items():
                    linha[f"avaliacao/{chave}"] = valor_av
            if config.chave_melhor:
                chave_m = config.chave_melhor if "/" in config.chave_melhor else f"avaliacao/{config.chave_melhor}"
                valor_melhor = linha.get(chave_m)
                passou = all(
                    chave in linha and np.isfinite(linha[chave]) and linha[chave] >= minimo
                    for chave, minimo in config.portao_melhor.items()
                )
                if config.portao_melhor and valor_melhor is not None:
                    linha["portao/passou"] = 1.0 if passou else 0.0
                if (passou and valor_melhor is not None and np.isfinite(valor_melhor)
                        and (melhor is None or valor_melhor > melhor)):
                    melhor = float(valor_melhor)
                    melhorou = True
                    torch.save({"rede": rede.state_dict(), "config": asdict(config)}, pasta / "melhor_rede.pt")
                    linha["avaliacao/melhor"] = melhor
            parar = bool(config.criterio_parada) and all(
                chave in linha and np.isfinite(linha[chave]) and linha[chave] >= minimo
                for chave, minimo in config.criterio_parada.items()
            )
            if parar:
                linha["parou_cedo"] = 1.0
            for chave, valor_l in linha.items():
                if chave not in ("atualizacao", "passo") and np.isfinite(valor_l):
                    registro(chave, valor_l, passo_global)
            registro.descarregar()
            historico.append(linha)
            # checkpoint também quando a melhor rede melhora: o "melhor" salvo nunca fica defasado
            if melhorou or (config.salvar_a_cada and atualizacao % config.salvar_a_cada == 0):
                _salvar_checkpoint(pasta, rede, otimizador, atualizacao, passo_global, melhor, config, janela, novidade.contagens)
            if parar:
                ultima = atualizacao
                break

        torch.save({"rede": rede.state_dict(), "config": asdict(config)}, pasta / "rede.pt")
        if ultima is None:
            ultima = max(atualizacao_inicial, config.atualizacoes)
        _salvar_checkpoint(pasta, rede, otimizador, ultima, passo_global, melhor, config, janela, novidade.contagens)
        return rede, historico
    finally:
        registro.fechar()
        if coletor:
            coletor.fechar()
        if envs:
            envs.close()


def _carregar_rede_inicial(rede: RedePolitica, config: ConfigPPO) -> None:
    salvo = torch.load(config.rede_inicial, map_location="cpu", weights_only=False)
    # acoes_globais é deduzida do ambiente; o load_state_dict confere o formato de qualquer jeito
    sem_globais = lambda d: {k: v for k, v in d.items() if k != "acoes_globais"}  # noqa: E731
    if sem_globais(salvo["config"]["rede"]) != sem_globais(config.rede):
        raise ValueError(
            f"rede_inicial {config.rede_inicial} tem outra arquitetura: "
            f"salva {salvo['config']['rede']} x atual {config.rede}"
        )
    rede.load_state_dict(salvo["rede"])


def _entropia_mascarada(dist, mascara: torch.Tensor) -> torch.Tensor:
    """Entropia só das ações válidas (as proibidas têm probabilidade 0 e não contam)."""
    p = dist.probs
    logp = torch.where(mascara, dist.logits, torch.zeros_like(dist.logits))
    return -(p * logp).sum(-1)


@torch.no_grad()
def escolher(rede: RedePolitica, obs: dict, mascara: np.ndarray, gulosa: bool, rng=None, disp=None) -> int:
    """Uma ação para UM ambiente. Gulosa = a de maior probabilidade; senão, sorteada."""
    disp = disp or next(rede.parameters()).device
    grid = torch.as_tensor(obs["grid"][None], dtype=torch.float32, device=disp)
    glob = torch.as_tensor(obs["global"][None], dtype=torch.float32, device=disp)
    notas, _ = rede(grid, glob)
    notas = notas[0].masked_fill(~torch.as_tensor(mascara, device=disp), NOTA_PROIBIDA)
    if gulosa:
        return int(notas.argmax())
    gerador = None
    if rng is not None:
        gerador = torch.Generator(device=disp)
        gerador.manual_seed(int(rng.integers(2**31)))
    return int(torch.multinomial(torch.softmax(notas, 0), 1, generator=gerador))
