"""Currículo de início tardio: partidas que começam de um instantâneo de uma fase de construção tardia."""

import functools
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from ambientes_tardios import ComTardia, ComTardiaVencida

from monstervale_ia import mini_td as mt
from monstervale_ia.ambiente import ACAO_CHAMAR, AmbienteMonstervale, TIPOS_POR_CELULA
from monstervale_ia.dados_jogo import carregar_catalogo, carregar_fase
from monstervale_ia.ppo import ConfigPPO, selecionar_para_janela, treinar
from monstervale_ia.trabalhador import chave_final

REDE_PEQUENA = {"largura": 8, "camadas": 1, "oculta": 8}
CHAVES_NOVAS = ("inicio_tardio", "onda_inicial", "meio_de_onda")


# --- Ferramentas -------------------------------------------------------------------------------


def _acao_aleatoria(env, rng) -> int:
    validas = np.flatnonzero(env.action_masks())
    if rng.random() < 0.3 and env.action_masks()[ACAO_CHAMAR]:
        return ACAO_CHAMAR
    return int(rng.choice(validas))


def _traco(fabrica, passos: int, semente: int) -> str:
    """Hash de tudo que o ambiente devolve (obs, máscara, recompensa, info sem as chaves novas) e do RNG dele."""
    env = fabrica()
    rng = np.random.default_rng(semente)
    h = hashlib.sha256()

    def somar(obs, mascara, info):
        h.update(obs["grid"].tobytes())
        h.update(obs["global"].tobytes())
        h.update(np.asarray(mascara, dtype=bool).tobytes())
        h.update(json.dumps({k: v for k, v in info.items() if k not in CHAVES_NOVAS}, sort_keys=True).encode())

    obs, info = env.reset(seed=semente)
    somar(obs, env.action_masks(), info)
    for _ in range(passos):
        obs, r, term, trunc, info = env.step(_acao_aleatoria(env, rng))
        h.update(np.float64(r).tobytes())
        somar(obs, env.action_masks(), info)
        if term or trunc:
            obs, info = env.reset()
            somar(obs, env.action_masks(), info)
    h.update(json.dumps(env.np_random.bit_generator.state, sort_keys=True).encode())
    return h.hexdigest()


def _hash_pesos(rede) -> str:
    h = hashlib.sha256()
    for nome, v in rede.state_dict().items():
        h.update(nome.encode())
        h.update(v.cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _treino_level_01(pasta) -> str:
    cfg = ConfigPPO(n_ambientes=2, passos_por_coleta=16, semente=1, pasta=str(pasta), rede=REDE_PEQUENA,
                    dispositivo="cpu", total_passos=2 * 2 * 16)
    rede, _ = treinar(functools.partial(AmbienteMonstervale, "level_01"), TIPOS_POR_CELULA, cfg)
    return _hash_pesos(rede)


def _impressao(sim) -> tuple:
    """Resumo comparável do estado de uma simulação."""
    return (
        sim.ouro, sim.vidas, sim.estado, sim.tempo, sim.ondas_iniciadas(), sim.contagem_proxima_onda,
        tuple((h.tipo, h.celula, h.nivel, h.vida) for h in sim.humanos),
    )


def _env_tardio(**extra) -> AmbienteMonstervale:
    base = dict(inicio_tardio=1.0, onda_inicio_tardio=2, max_instantaneos=4)
    base.update(extra)
    env = AmbienteMonstervale("level_02", **base)
    env.reset(seed=0)
    env.sim.invencivel = True  # a rede não precisa vencer: o foco é o estado salvo
    return env


def _jogar_ondas(env, rng, ondas: int) -> list[int]:
    """Joga ações aleatórias até chamar `ondas` ondas (ou a partida acabar). Devolve as ações."""
    acoes, chamadas = [], 0
    while chamadas < ondas:
        acao = _acao_aleatoria(env, rng)
        acoes.append(acao)
        _, _, term, trunc, _ = env.step(acao)
        chamadas += acao == ACAO_CHAMAR
        if term or trunc:
            break
    return acoes


# --- Com inicio_tardio = 0 o ambiente é o de antes ---------------------------------------------
# Hashes medidos no commit 606edfe (sem o início tardio): ver os helpers acima.

HASH_TRACO_LEVEL_01 = "c46270088fc427b34a7b267d1c3e9fbcba12adf8b7bdfe1c354a95481748c48f"
HASH_TRACO_LEVEL_02 = "4a0829b9c859fd801509759615bedcecf114ba88055f3c29b95ecbe7ed72f1de"
HASH_TREINO_LEVEL_01 = "e611264d287be3c1e56649ccfe87f84343b90de53aaf9cb925e00951ecd74f15"


@pytest.mark.parametrize("fase, esperado", [("level_01", HASH_TRACO_LEVEL_01), ("level_02", HASH_TRACO_LEVEL_02)])
def test_zero_tem_obs_mascara_recompensa_info_e_rng_identicos_ao_de_antes(fase, esperado):
    assert _traco(functools.partial(AmbienteMonstervale, fase), 40, 3) == esperado


def test_zero_nao_captura_nem_sorteia():
    env = AmbienteMonstervale("level_02", onda_inicio_tardio=1)
    env.reset(seed=0)
    estado = json.dumps(env.np_random.bit_generator.state, sort_keys=True)
    _jogar_ondas(env, np.random.default_rng(0), 2)
    assert env._instantaneos == []
    outro = AmbienteMonstervale("level_02")
    outro.reset(seed=0)
    assert estado == json.dumps(outro.np_random.bit_generator.state, sort_keys=True)  # nenhum sorteio no reset
    _, info = env.reset()
    assert info["inicio_tardio"] is False and info["onda_inicial"] == 1  # chaves sempre presentes, valores neutros


def test_treino_curto_level_01_sincrono_e_bit_a_bit_igual_ao_de_antes(tmp_path):
    antes = torch.get_num_threads()
    torch.set_num_threads(1)  # o hash vale para 1 thread (a soma em float32 depende do nº de threads)
    try:
        assert _treino_level_01(tmp_path) == HASH_TREINO_LEVEL_01
    finally:
        torch.set_num_threads(antes)


# --- Instantâneos --------------------------------------------------------------------------------


def test_restaurada_igual_a_original_passo_a_passo():
    """Joga a original e, em paralelo, uma restaurada do ponto capturado, com as mesmas ações."""
    original = _env_tardio()
    rng = np.random.default_rng(1)
    while not original._instantaneos:
        _jogar_ondas(original, rng, 1)
    restaurada = AmbienteMonstervale("level_02", inicio_tardio=1.0, onda_inicio_tardio=2)
    restaurada._instantaneos = list(original._instantaneos)
    restaurada.reset(seed=9)
    restaurada.sim.invencivel = True
    assert restaurada.quadro == original.quadro
    np.testing.assert_array_equal(restaurada._observacao()["grid"], original._observacao()["grid"])
    np.testing.assert_array_equal(restaurada._observacao()["global"], original._observacao()["global"])
    np.testing.assert_array_equal(restaurada.action_masks(), original.action_masks())  # máscara certa no estado restaurado
    assert restaurada.action_masks()[ACAO_CHAMAR] and restaurada._acoes_nesta_construcao == 0
    rng2 = np.random.default_rng(4)
    for _ in range(60):
        acao = _acao_aleatoria(original, rng2)
        o1, r1, t1, u1, i1 = original.step(acao)
        o2, r2, t2, u2, i2 = restaurada.step(acao)
        np.testing.assert_array_equal(o1["grid"], o2["grid"])
        np.testing.assert_array_equal(o1["global"], o2["global"])
        assert r1 == r2 and t1 == t2 and u1 == u2
        for chave in ("quadro", "onda", "vidas", "ouro", "estado", "estrelas", "composicao"):
            assert i1[chave] == i2[chave], chave
        np.testing.assert_array_equal(original.action_masks(), restaurada.action_masks())
        if t1 or u1:
            break


def test_a_copia_e_independente():
    env = _env_tardio()
    rng = np.random.default_rng(1)
    while not env._instantaneos:
        _jogar_ondas(env, rng, 1)
    sim_salvo, _ = env._instantaneos[0]
    antes = _impressao(sim_salvo)
    assert sim_salvo is not env.sim
    assert all(a is not b for a in sim_salvo.humanos for b in env.sim.humanos)
    _jogar_ondas(env, rng, 2)  # joga a original
    assert _impressao(sim_salvo) == antes
    outra = AmbienteMonstervale("level_02", inicio_tardio=1.0, onda_inicio_tardio=2)
    outra._instantaneos = [(sim_salvo, 0)]
    outra.reset(seed=3)
    outra.sim.invencivel = True
    assert outra.sim is not sim_salvo
    _jogar_ondas(outra, rng, 2)  # joga a restaurada
    assert _impressao(sim_salvo) == antes
    # os dados estáticos compartilhados no deepcopy nunca mudam
    assert env._catalogo == carregar_catalogo() and env._dados_fase == carregar_fase("level_02")


def test_instantaneo_nao_muda_quando_a_original_continua_e_perde_no_meio_de_uma_onda():
    """Sem invencibilidade: a original segue chamando ondas até perder; o instantâneo (inclusive ondas ativas,
    monstros e os bloqueados de cada humano) tem que ficar byte a byte igual e reproduzir a continuação."""
    env = AmbienteMonstervale("level_02", inicio_tardio=1.0, onda_inicio_tardio=3, max_instantaneos=1)
    env.reset(seed=0)  # sem invencível: a partida pode ser perdida
    rng = np.random.default_rng(1)
    while not env._instantaneos:
        _, _, term, trunc, _ = env.step(_acao_aleatoria(env, rng))
        assert not (term or trunc)
    sim_salvo, quadro = env._instantaneos[0]
    antes = pickle.dumps(sim_salvo)
    assert sim_salvo.humanos  # há quem bloqueie
    # a original continua, só chamando ondas (e melhorando/pondo nada), até perder
    acoes, estado_final = [], None
    for _ in range(400):
        acao = ACAO_CHAMAR if env.action_masks()[ACAO_CHAMAR] else int(np.flatnonzero(env.action_masks())[0])
        acoes.append(acao)
        _, _, term, trunc, info = env.step(acao)
        if term or trunc:
            estado_final = info["estado"]
            break
    assert estado_final == "lost" and len(acoes) >= 2
    assert pickle.dumps(sim_salvo) == antes
    # reproduz a continuação a partir do instantâneo: mesmo fim, e o instantâneo segue intacto
    outra = AmbienteMonstervale("level_02", inicio_tardio=1.0, onda_inicio_tardio=3)
    outra._instantaneos = [(sim_salvo, quadro)]
    outra.reset(seed=5)
    for acao in acoes:
        _, _, term, trunc, info = outra.step(acao)
    assert (term, info["estado"], info["quadro"]) == (True, "lost", env.quadro)
    assert pickle.dumps(sim_salvo) == antes


def test_a_copia_so_compartilha_com_a_origem_os_dados_estaticos_e_as_rotas():
    env = _env_tardio(onda_inicio_tardio=3)
    rng = np.random.default_rng(1)
    while not env._instantaneos:
        _jogar_ondas(env, rng, 1)
    copia, _ = env._instantaneos[0]
    compartilhados = []

    def ids(o):
        pilha = [o]
        resultado = {}
        while pilha:
            x = pilha.pop()
            if id(x) in resultado or isinstance(x, (str, bytes, int, float, bool, type(None), type)):
                continue
            resultado[id(x)] = x
            if isinstance(x, dict):
                pilha.extend(x.keys()); pilha.extend(x.values())
            elif isinstance(x, (list, tuple, set, frozenset)):
                pilha.extend(x)
            elif hasattr(x, "__dict__"):
                pilha.extend(vars(x).values())
            elif hasattr(x, "__slots__"):
                pilha.extend(getattr(x, n) for n in x.__slots__ if hasattr(x, n))
        return resultado

    permitido = set(env._memo_estatico)
    for estatico in (env._catalogo, env._dados_fase, *env.sim.rotas):  # dados estáticos e rotas: imutáveis
        permitido |= set(ids(estatico))
    da_origem, da_copia = ids(env.sim), ids(copia)
    for i, objeto in da_copia.items():
        if i in da_origem and isinstance(objeto, (list, dict, set)) and i not in permitido:
            compartilhados.append(type(objeto).__name__)
    assert compartilhados == []
    assert id(copia._ondas_ativas) not in da_origem and all(
        id(a.bloqueados) not in da_origem for a in copia.humanos)


def test_so_captura_de_partidas_completas_e_a_partir_da_onda_pedida():
    env = AmbienteMonstervale("level_02", inicio_tardio=0.5, onda_inicio_tardio=3, max_instantaneos=8)
    env.reset(seed=0)
    env.sim.invencivel = True
    rng = np.random.default_rng(1)
    _jogar_ondas(env, rng, 1)
    assert len(env._instantaneos) == 0  # depois da onda 1 a próxima é a 2
    _jogar_ondas(env, rng, 1)
    assert len(env._instantaneos) == 1  # depois da 2 a próxima é a 3: já vale
    assert env._instantaneos[0][0].ondas_iniciadas() == 2
    # partida tardia não captura
    env.inicio_tardio = 1.0
    env.reset()
    assert env._tardia
    env.sim.invencivel = True
    _jogar_ondas(env, rng, 2)
    assert len(env._instantaneos) == 1


def test_partida_com_classe_bloqueada_nao_captura():
    env = AmbienteMonstervale("level_02", inicio_tardio=0.5, onda_inicio_tardio=1, bloqueio=("warrior",),
                              fracao_bloqueio=1.0)
    _, info = env.reset(seed=0)
    assert info["bloqueio"] == 1.0
    env.sim.invencivel = True
    _jogar_ondas(env, np.random.default_rng(0), 2)
    assert env._instantaneos == []


def test_reservatorio_e_limitado_e_deterministico():
    def jogar(semente):
        env = AmbienteMonstervale("level_02", inicio_tardio=0.0001, onda_inicio_tardio=1, max_instantaneos=2)
        env.reset(seed=semente)
        env.sim.invencivel = True
        rng = np.random.default_rng(semente)
        for _ in range(2):  # 4 partidas de 1 onda: capturam mais de 2 vezes
            _jogar_ondas(env, rng, 2)
            env.sim.estado = "won"  # fecha a partida na marra; o reset vem do laço
            env.reset()
            env.sim.invencivel = True
            assert len(env._instantaneos) <= 2
        return [_impressao(s) for s, _ in env._instantaneos]

    a = jogar(0)
    assert len(a) == 2
    assert a == jogar(0)


def test_reset_tardio_info_e_bloqueio():
    env = AmbienteMonstervale("level_02", inicio_tardio=1.0, onda_inicio_tardio=3, bloqueio=("warrior",),
                              fracao_bloqueio=1.0)
    env.reset(seed=0)  # sem reservatório: partida normal (e a bloqueada, pois fracao_bloqueio = 1)
    assert env._bloqueada is not None
    # com reservatório (injetado), a partida tardia nunca sorteia bloqueio
    base = _env_tardio(onda_inicio_tardio=3)
    rng = np.random.default_rng(1)
    while not base._instantaneos:
        _jogar_ondas(base, rng, 1)
    env._instantaneos = list(base._instantaneos)
    _, info = env.reset()
    assert info["inicio_tardio"] is True and info["onda_inicial"] == 3 and info["bloqueio"] == 0.0
    assert env._bloqueada is None and (env._liberadas_partida == env._classes_liberadas).all()
    assert all(info[f"colocou_{c}"] == 0 for c in ("archer", "warrior"))
    assert info["quadro"] == env._instantaneos[0][1]


def test_gravar_desliga_o_inicio_tardio():
    env = AmbienteMonstervale("level_02", gravar=True, inicio_tardio=1.0, onda_inicio_tardio=1)
    assert env.inicio_tardio == 0.0
    env.reset(seed=0)
    _jogar_ondas(env, np.random.default_rng(0), 1)
    assert env._instantaneos == []


def test_argumentos_invalidos():
    for ruim in (dict(inicio_tardio=1.5), dict(onda_inicio_tardio=0), dict(max_instantaneos=0)):
        with pytest.raises(ValueError):
            AmbienteMonstervale("level_01", **ruim)


# --- Métricas do treino --------------------------------------------------------------------------


def _config(tmp_path, **extra) -> ConfigPPO:
    base = dict(n_ambientes=3, passos_por_coleta=24, semente=1, pasta=str(tmp_path), rede=REDE_PEQUENA,
                dispositivo="cpu", total_passos=5 * 3 * 24, janela_partidas=4)
    base.update(extra)
    return ConfigPPO(**base)


def test_chaves_do_inicio_viajam_no_resumo_da_partida():
    assert chave_final("inicio_tardio") and chave_final("onda_inicial")


def test_selecionar_para_janela_ignora_tardias_e_bloqueadas():
    partidas = [{"id": 1}, {"id": 2, "inicio_tardio": 1.0}, {"id": 3, "bloqueio": 1.0}, {"id": 4, "inicio_tardio": 0.0}]
    assert [p["id"] for p in selecionar_para_janela(partidas)] == [1, 4]


@pytest.mark.parametrize("assincrono", [False, True])
def test_janela_partida_e_livre_ignoram_tardias_e_tardia_aparece(tmp_path, assincrono):
    ComTardia.fechadas.clear()
    _, hist = treinar(ComTardia, mt.TIPOS_POR_CELULA, _config(tmp_path, assincrono=assincrono))
    com_tardia = [h for h in hist if "tardia/partidas" in h]
    assert com_tardia, "o ambiente falso tem partidas tardias: tardia/* deveria aparecer"
    for h in com_tardia:
        assert h["tardia/partidas"] >= 1
        assert 0.0 <= h["tardia/vitorias"] <= 1.0
        assert h["tardia/onda"] >= 1
    # partida/* só vê as completas: nunca vem a chave de como começou
    assert all("partida/inicio_tardio" not in h and "partida/onda_inicial" not in h for h in hist)
    completas = sum(h.get("partidas", 0) for h in hist)
    tardias = sum(h.get("tardia/partidas", 0) for h in hist)
    assert completas >= 3 and tardias >= 1
    # partida/* só vê as completas (onda deslocada +50 e retorno +1000 só nas tardias): nunca se misturam
    for h in hist:
        if "partida/onda" in h:
            assert h["partida/onda"] < ComTardia.DESLOCA_ONDA and h["partida/retorno"] < ComTardia.BONUS_RETORNO / 2
        if "tardia/onda" in h:
            assert h["tardia/onda"] >= ComTardia.DESLOCA_ONDA
    if not assincrono:
        # contagem independente (o registro do próprio ambiente falso): cada partida fechada cai num só grupo
        assert completas == ComTardia.fechadas.count(False) and tardias == ComTardia.fechadas.count(True)
        assert completas + tardias == len(ComTardia.fechadas)
        # a média de partida/onda é a ponderada só das completas (a de tardia/onda, só das tardias)
        for h in hist:
            if "partida/onda" in h and "tardia/onda" in h:
                assert h["partida/onda"] != h["tardia/onda"]


def test_sem_tardias_nao_ha_metricas_tardia_e_partida_e_a_de_antes(tmp_path):
    _, hist = treinar(mt.MiniTD, mt.TIPOS_POR_CELULA, _config(tmp_path))
    assert all(not any(k.startswith("tardia/") for k in h) for h in hist)
    assert any("partida/retorno" in h for h in hist)


def test_a_janela_so_conta_partidas_completas(tmp_path):
    # completas terminam sem estrelas e tardias com 3: se alguma tardia entrasse na janela, a taxa sairia de 0
    ComTardia.fechadas.clear()
    _, hist = treinar(ComTardiaVencida, mt.TIPOS_POR_CELULA,
                      _config(tmp_path / "a", janela_partidas=3, total_passos=8 * 3 * 24))
    com_janela = [h for h in hist if "janela/vitorias" in h]
    assert com_janela
    assert ComTardia.fechadas.count(True) >= 1  # houve tardias vitoriosas para contaminar a janela
    assert all(h["janela/vitorias"] == 0.0 and h["janela/tres_estrelas"] == 0.0 for h in com_janela)


def test_determinismo_com_semente_fixa_sincrono(tmp_path):
    r1, h1 = treinar(ComTardia, mt.TIPOS_POR_CELULA, _config(tmp_path / "a"))
    r2, h2 = treinar(ComTardia, mt.TIPOS_POR_CELULA, _config(tmp_path / "b"))
    assert _hash_pesos(r1) == _hash_pesos(r2)
    chaves = ("tardia/partidas", "tardia/vitorias", "tardia/onda", "partida/retorno", "partidas")
    assert [{k: h.get(k) for k in chaves} for h in h1] == [{k: h.get(k) for k in chaves} for h in h2]


def test_determinismo_assincrono_das_metricas_agregadas(tmp_path):
    # no assíncrono a ordem de chegada varia entre atualizações: o total de tardias/completas fechadas é que é estável
    def somas(pasta):
        _, h = treinar(ComTardia, mt.TIPOS_POR_CELULA, _config(pasta, assincrono=True))
        return (sum(x.get("tardia/partidas", 0) for x in h) + sum(x.get("partidas", 0) for x in h),
                sum(x.get("tardia/partidas", 0) for x in h))

    a, b = somas(tmp_path / "a"), somas(tmp_path / "b")
    assert a == b


# --- treinar_fase.py -----------------------------------------------------------------------------

RAIZ = Path(__file__).resolve().parent.parent


def _ferramenta():
    sys.path.insert(0, str(RAIZ / "ferramentas"))
    try:
        import treinar_fase
    finally:
        sys.path.pop(0)
    return treinar_fase


def test_retomar_preserva_as_opcoes_de_inicio_tardio(tmp_path):
    ferramenta = _ferramenta()
    (tmp_path / "ambiente.json").write_text(
        json.dumps({"fase": "level_02", "bloqueio": [], "fracao_bloqueio": 0.0, "inicio_tardio": 0.3,
                    "onda_inicio_tardio": 7, "max_instantaneos": 5}), encoding="utf-8")
    ambiente = ferramenta.ler_ambiente(tmp_path)
    assert (ambiente["inicio_tardio"], ambiente["onda_inicio_tardio"], ambiente["max_instantaneos"]) == (0.3, 7, 5)
    env = functools.partial(AmbienteMonstervale, "level_02", **ferramenta.opcoes_do_ambiente(ambiente))()
    assert (env.inicio_tardio, env.onda_inicio_tardio, env.max_instantaneos) == (0.3, 7, 5)


def test_ambiente_json_antigo_le_com_inicio_tardio_desligado(tmp_path):
    ferramenta = _ferramenta()
    (tmp_path / "ambiente.json").write_text(json.dumps({"fase": "level_02", "bloqueio": ["warrior"]}), encoding="utf-8")
    assert ferramenta.ler_ambiente(tmp_path)["inicio_tardio"] == 0.0
    (tmp_path / "ambiente.json").unlink()
    (tmp_path / "fase.txt").write_text("level_01", encoding="utf-8")
    antigo = ferramenta.ler_ambiente(tmp_path)
    assert antigo["inicio_tardio"] == 0.0 and antigo["fase"] == "level_01"
    assert set(ferramenta.opcoes_do_ambiente(antigo)) == {"bloqueio", "fracao_bloqueio"}  # fábrica como antes


def test_principal_grava_e_retoma_as_opcoes_do_inicio_tardio(tmp_path, monkeypatch):
    import monstervale_ia.ppo as ppo
    script = _ferramenta()
    monkeypatch.setattr(script, "RAIZ", tmp_path)
    capturado = []

    def falso_treinar(fabrica, tipos, config, avaliacao=None, retomar=False):
        capturado.append(fabrica)
        return None, []

    monkeypatch.setattr(ppo, "treinar", falso_treinar)
    monkeypatch.setattr(sys, "argv", ["x", "--fase", "level_02", "--nome", "t", "--inicio-tardio", "0.3",
                                      "--onda-inicio", "7", "--max-instantaneos", "5", "--passos", "10"])
    script.principal()
    pasta = tmp_path / "resultados" / "treinos" / "t"
    salvo = json.loads((pasta / "ambiente.json").read_text(encoding="utf-8"))
    assert (salvo["inicio_tardio"], salvo["onda_inicio_tardio"], salvo["max_instantaneos"]) == (0.3, 7, 5)
    assert capturado[0].keywords["inicio_tardio"] == 0.3
    (pasta / "config.json").write_text(json.dumps({"total_passos": 10}), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["x", "--nome", "t", "--retomar", "--inicio-tardio", "0.9"])  # ignorado
    script.principal()
    assert capturado[-1].keywords == {"bloqueio": (), "fracao_bloqueio": 0.0, "inicio_tardio": 0.3,
                                      "onda_inicio_tardio": 7, "max_instantaneos": 5}
