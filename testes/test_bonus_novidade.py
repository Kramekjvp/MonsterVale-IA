"""Bônus de novidade por contagem (exploração intrínseca por composição de exército)."""

import hashlib
import math

import numpy as np
import pytest
import torch
import gymnasium as gym
from ambientes_falsos import ComComposicao

from monstervale_ia import mini_td as mt
from monstervale_ia.ambiente import (
    ACAO_CHAMAR, CLASSES, TIPO_MELHORAR, AmbienteMonstervale, indice_acao,
)
from monstervale_ia.ppo import ConfigPPO, ContadorNovidade, treinar

REDE_PEQUENA = {"largura": 8, "camadas": 1, "oculta": 8}
G, A, M = (CLASSES.index(c) for c in ("warrior", "archer", "mage"))


def _bit(classe: int, nivel: int) -> int:
    return 1 << (classe * 3 + nivel - 1)


def _config(tmp_path, **extra) -> ConfigPPO:
    base = dict(n_ambientes=3, passos_por_coleta=16, semente=1, pasta=str(tmp_path), rede=REDE_PEQUENA,
                dispositivo="cpu", total_passos=4 * 3 * 16)
    base.update(extra)
    return ConfigPPO(**base)


def _pesos(rede):
    return {k: v.clone() for k, v in rede.state_dict().items()}


def _iguais(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


# --- Ambiente ----------------------------------------------------------------------------


def test_composicao_em_partida_roteirizada():
    env = AmbienteMonstervale("level_02")
    _, info = env.reset(seed=0)
    assert info["composicao"] == 0
    celulas = env.mapa.celulas_junto_a_estrada()
    _, _, _, _, info = env.step(indice_acao(G, *celulas[0]))
    assert info["composicao"] == _bit(G, 1)
    assert env.composicao_chamada == -1  # não foi chamada de onda
    assert env.action_masks()[indice_acao(TIPO_MELHORAR, *celulas[0])], "ouro inicial deveria pagar a melhoria"
    _, _, _, _, info = env.step(indice_acao(TIPO_MELHORAR, *celulas[0]))
    assert info["composicao"] == _bit(G, 2)  # o nível 1 sumiu: só há um guerreiro, agora no 2
    env.sim.ouro += 1000  # o ouro inicial acabou; o foco aqui é o descritor
    assert env.action_masks()[indice_acao(M, *celulas[1])]
    _, _, _, _, info = env.step(indice_acao(M, *celulas[1]))
    assert info["composicao"] == _bit(G, 2) | _bit(M, 1)


def test_composicao_da_chamada_e_a_de_antes_da_onda():
    env = AmbienteMonstervale("level_02")
    env.reset(seed=0)
    env.step(indice_acao(A, *env.mapa.celulas_junto_a_estrada()[0]))
    assert env._composicao() == _bit(A, 1)
    _, _, _, _, info = env.step(ACAO_CHAMAR)
    assert env.composicao_chamada == _bit(A, 1)
    assert "composicao" in info
    outra = indice_acao(A, *env.mapa.celulas_junto_a_estrada()[1])
    if env.action_masks()[outra]:
        env.step(outra)
        assert env.composicao_chamada == -1  # passo de construção não é chamada


def test_composicao_nao_muda_o_resto_do_info():
    env = AmbienteMonstervale("level_01")
    _, info = env.reset(seed=0)
    assert {"fase", "quadro", "onda", "vidas", "ouro", "estado", "estrelas", "bloqueio"} <= info.keys()


# --- Contador ------------------------------------------------------------------------------


def test_beta_decai_linearmente_ate_zero():
    c = ContadorNovidade(beta0=0.2, ate=0.5, total_passos=1000)
    assert c.beta(0) == pytest.approx(0.2)
    assert c.beta(250) == pytest.approx(0.1)
    assert c.beta(500) == 0.0
    assert c.beta(900) == 0.0


def test_bonus_cai_com_raiz_de_n_e_e_global():
    c = ContadorNovidade(beta0=0.4, ate=1.0, total_passos=100)
    b = [c.bonificar(5, 0.4) for _ in range(4)]  # "ambientes" diferentes usam o mesmo contador
    assert b == pytest.approx([0.4 / math.sqrt(n) for n in (1, 2, 3, 4)])
    assert c.bonificar(9, 0.4) == pytest.approx(0.4)  # descritor novo recomeça
    assert c.contagens == {5: 4, 9: 1}
    assert c.bonificar(-1, 0.4) == 0.0 and -1 not in c.contagens  # sem composição, sem bônus


def test_contador_guarda_e_carrega_estado():
    c = ContadorNovidade(0.1, 0.5, 100)
    c.bonificar(2, 0.1), c.bonificar(2, 0.1)
    d = ContadorNovidade(0.1, 0.5, 100)
    d.carregar(c.estado())
    assert d.contagens == {2: 2}
    d.carregar(None)  # checkpoint antigo
    assert d.contagens == {}


# --- Treino ----------------------------------------------------------------------------------


@pytest.mark.parametrize("assincrono", [False, True])
def test_metricas_e_retorno_extrinseco_intacto(tmp_path, assincrono):
    # taxa 0: a rede não muda, então as ações (mesma semente) são as mesmas com e sem bônus
    base = dict(assincrono=assincrono, taxa_aprendizado=0.0, total_passos=3 * 3 * 16)
    _, sem = treinar(ComComposicao, mt.TIPOS_POR_CELULA, _config(tmp_path / "a", **base))
    _, com = treinar(ComComposicao, mt.TIPOS_POR_CELULA,
                     _config(tmp_path / "b", bonus_novidade=0.5, bonus_novidade_ate=1.0, **base))
    assert all("novidade/beta" not in h for h in sem)
    assert com[0]["novidade/beta"] == pytest.approx(0.5)
    assert com[-1]["novidade/beta"] < com[0]["novidade/beta"]
    assert 1 <= com[-1]["novidade/descritores"] <= 2
    assert all(h["novidade/bonus_medio"] > 0 for h in com)
    assert any("partida/retorno_intrinseco" in h for h in com)
    assert all("partida/retorno_intrinseco" not in h for h in sem)
    if not assincrono:  # no assíncrono a ordem de chegada muda quais partidas fecham em cada atualização
        for a, b in zip(sem, com):
            assert ("partida/retorno" in a) == ("partida/retorno" in b)
            if "partida/retorno" in a:
                assert b["partida/retorno"] == pytest.approx(a["partida/retorno"])
                assert b["partida/retorno_intrinseco"] > 0


def test_beta_zero_e_bit_a_bit_igual_e_sem_metricas(tmp_path):
    r1, h1 = treinar(mt.MiniTD, mt.TIPOS_POR_CELULA, _config(tmp_path / "a"))
    r2, h2 = treinar(mt.MiniTD, mt.TIPOS_POR_CELULA, _config(tmp_path / "b"))
    assert _iguais(_pesos(r1), _pesos(r2))
    assert all(not any(k.startswith("novidade/") for k in h) for h in h1)
    assert [h.get("perda_valor") for h in h1] == [h.get("perda_valor") for h in h2]


def test_mini_td_com_bonus_nao_quebra_e_nao_recebe_bonus(tmp_path):
    r1, _ = treinar(mt.MiniTD, mt.TIPOS_POR_CELULA, _config(tmp_path / "a"))
    r2, h2 = treinar(mt.MiniTD, mt.TIPOS_POR_CELULA, _config(tmp_path / "b", bonus_novidade=0.3))
    assert _iguais(_pesos(r1), _pesos(r2))  # sem composição: nada muda
    assert all(h["novidade/descritores"] == 0 for h in h2)
    assert all(h.get("partida/retorno_intrinseco", 0.0) == 0.0 for h in h2)


def test_contador_vai_no_checkpoint_e_o_retomar_continua(tmp_path):
    lote = 3 * 16
    cfg = dict(total_passos=4 * lote, bonus_novidade=0.2, bonus_novidade_ate=1.0)

    def queda(rede, passo):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        treinar(ComComposicao, mt.TIPOS_POR_CELULA,
                _config(tmp_path, salvar_a_cada=1, avaliar_a_cada=3, **cfg), avaliacao=queda)
    antes = torch.load(tmp_path / "checkpoint.pt", weights_only=False)["novidade"]
    assert antes and sum(antes.values()) > 0
    _, hist = treinar(ComComposicao, mt.TIPOS_POR_CELULA, _config(tmp_path, retomar=True, **cfg))
    assert hist[0]["novidade/descritores"] >= len(antes)
    depois = torch.load(tmp_path / "checkpoint.pt", weights_only=False)["novidade"]
    assert all(depois[k] >= v for k, v in antes.items()) and sum(depois.values()) > sum(antes.values())


def test_checkpoint_antigo_sem_contador_comeca_vazio(tmp_path):
    lote = 3 * 16
    treinar(ComComposicao, mt.TIPOS_POR_CELULA,
            _config(tmp_path, salvar_a_cada=1, total_passos=2 * lote, bonus_novidade=0.2))
    estado = torch.load(tmp_path / "checkpoint.pt", weights_only=False)
    estado.pop("novidade")
    estado["config"]["total_passos"] = 4 * lote
    torch.save(estado, tmp_path / "checkpoint.pt")
    _, hist = treinar(ComComposicao, mt.TIPOS_POR_CELULA,
                      _config(tmp_path, retomar=True, total_passos=4 * lote, bonus_novidade=0.2))
    assert hist and np.isfinite(hist[-1]["perda_valor"])


# --- Ambiente real no SyncVectorEnv (autoreset SAME_STEP, como o ppo.py usa) -------------------


def test_composicao_da_onda_final_sobrevive_ao_autoreset_do_mesmo_passo():
    # Se o reset() zerasse composicao_chamada, a onda que fecha a partida perderia o descritor.
    envs = gym.vector.SyncVectorEnv([lambda: AmbienteMonstervale("level_01")] * 1,
                                    autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)
    envs.reset(seed=0)
    env = envs.envs[0].unwrapped
    envs.step(np.array([indice_acao(A, *env.mapa.celulas_junto_a_estrada()[0])]))
    terminou = False
    for _ in range(60):
        esperada = env._composicao()
        assert esperada == _bit(A, 1)
        _, _, term, trunc, _ = envs.step(np.array([ACAO_CHAMAR]))
        assert env.composicao_chamada == esperada  # lido depois do step, com o reset já feito
        if term[0] or trunc[0]:
            terminou = True
            break
        assert env.action_masks()[ACAO_CHAMAR]
    assert terminou, "a partida deveria acabar (vitória ou derrota) dentro do limite de ondas"
    assert env.sim.estado == "playing"  # o autoreset já aconteceu: o exército foi zerado, o descritor não
    assert env._composicao() == 0


# --- Contagens acumulam e vão no checkpoint ------------------------------------------------------


class ContaChamadas(ComComposicao):
    """ComComposicao que conta (em processo, só no modo síncrono) as chamadas de onda feitas."""

    total = 0

    def step(self, acao):
        resultado = super().step(acao)
        if self.composicao_chamada >= 0:
            ContaChamadas.total += 1
        return resultado


def test_contagens_acumulam_entre_atualizacoes(tmp_path):
    ContaChamadas.total = 0
    treinar(ContaChamadas, mt.TIPOS_POR_CELULA,
            _config(tmp_path, bonus_novidade=0.2, bonus_novidade_ate=1.0))  # 4 atualizações
    contagens = torch.load(tmp_path / "checkpoint.pt", weights_only=False)["novidade"]
    assert ContaChamadas.total > 4  # sanidade: mais de uma chamada por atualização
    assert sum(contagens.values()) == ContaChamadas.total  # nada foi zerado no meio do treino


def test_retomar_le_o_contador_salvo(tmp_path):
    lote = 3 * 16
    cfg = dict(total_passos=4 * lote, bonus_novidade=0.2, bonus_novidade_ate=1.0)

    def queda(rede, passo):
        raise KeyboardInterrupt

    ContaChamadas.total = 0
    with pytest.raises(KeyboardInterrupt):
        treinar(ContaChamadas, mt.TIPOS_POR_CELULA,
                _config(tmp_path, salvar_a_cada=1, avaliar_a_cada=3, **cfg), avaliacao=queda)
    antes = torch.load(tmp_path / "checkpoint.pt", weights_only=False)["novidade"]
    ContaChamadas.total = 0
    treinar(ContaChamadas, mt.TIPOS_POR_CELULA, _config(tmp_path, retomar=True, **cfg))
    depois = torch.load(tmp_path / "checkpoint.pt", weights_only=False)["novidade"]
    assert ContaChamadas.total > 0
    assert sum(depois.values()) == sum(antes.values()) + ContaChamadas.total


# --- β0 = 0 é o comportamento de antes ---------------------------------------------------------


def _hash_pesos(rede) -> str:
    h = hashlib.sha256()
    for nome, v in rede.state_dict().items():
        h.update(nome.encode())
        h.update(v.cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


# Pesos do MiniTD (semente 1, 4 atualizações, 3 ambientes, 16 passos, rede pequena, CPU, síncrono) com β0 = 0,
# e 1 thread do torch (a soma em float32 depende do nº de threads), medidos no commit anterior ao bônus de novidade.
# Para regenerar (se o PyTorch mudar de versão): rode
# treinar(mt.MiniTD, mt.TIPOS_POR_CELULA, _config(pasta)) e imprima _hash_pesos(rede).
HASH_DOURADO_BETA_ZERO = "d4763bad72fc212c92165b91b36d7f44f425d8781e7c692ba73bb8945d2509cb"


@pytest.fixture
def uma_thread():
    antes = torch.get_num_threads()
    torch.set_num_threads(1)  # outros testes/agentes mexem nisso; o hash dourado vale para 1 thread
    yield
    torch.set_num_threads(antes)


def test_beta_zero_com_composicao_e_igual_ao_sem_composicao_e_ao_dourado(tmp_path, uma_thread):
    r1, h1 = treinar(ComComposicao, mt.TIPOS_POR_CELULA, _config(tmp_path / "a"))
    r2, h2 = treinar(mt.MiniTD, mt.TIPOS_POR_CELULA, _config(tmp_path / "b"))
    assert _iguais(_pesos(r1), _pesos(r2))  # a composição não pode mexer em nada com β0 = 0
    assert [h.get("perda_valor") for h in h1] == [h.get("perda_valor") for h in h2]
    assert [h.get("perda_politica") for h in h1] == [h.get("perda_politica") for h in h2]
    # nenhum sorteio extra de torch: só o hash dourado pega isso
    assert _hash_pesos(r2) == HASH_DOURADO_BETA_ZERO
    # nenhum sorteio extra do numpy global (o treino só o semeia): o estado é o do seed recém-feito
    estado = np.random.get_state()
    np.random.seed(1)
    esperado = np.random.get_state()
    assert estado[0] == esperado[0] and np.array_equal(estado[1], esperado[1]) and estado[2:] == esperado[2:]
