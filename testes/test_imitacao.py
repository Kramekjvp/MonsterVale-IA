"""Imitação das partidas humanas: repetição no ambiente, clonagem de comportamento e perda auxiliar do PPO."""

import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

from monstervale_ia import imitacao as im
from monstervale_ia import mini_td as mt
from monstervale_ia.ambiente import ACAO_CHAMAR, TIPOS_POR_CELULA, AmbienteMonstervale
from monstervale_ia.ppo import ConfigPPO, criar_rede, treinar

REDE_PEQUENA = {"largura": 8, "camadas": 1, "oculta": 8}
MELHOR_HUMANA = "partida_2026-11-06_17-02-07_level_02.json"  # 3★, 19 vidas
FRACA = "partida_2026-11-06_21-15-09_level_02.json"  # humano 2★
PERDE_NO_AMBIENTE = "partida_2026-11-06_14-38-38_level_02.json"  # humano 3★, o ambiente perde


@pytest.fixture(scope="module")
def reps():
    return {d.arquivo: d for d in im.repeticoes("level_02")}


@pytest.fixture
def uma_thread():
    antes = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(antes)


# --- Repetição no ambiente ----------------------------------------------------------------------


def test_repeticoes_ignoram_closed_e_restarted(reps):
    assert len(reps) == 5  # das 8 partidas da fase, 2 'restarted' e 1 'closed' ficam de fora
    assert all(d.resultado_humano in ("won", "lost") for d in reps.values())


def test_repeticao_da_melhor_partida_humana_vence_3_estrelas(reps):
    d = reps[MELHOR_HUMANA]
    assert (d.estado, d.estrelas, d.vidas) == ("won", 3, 18)
    assert (d.feitas, d.invalidas) == (12, 0)
    assert int((d.acoes == ACAO_CHAMAR).sum()) == 12  # as 12 ondas da fase, incluídas como passos
    assert len(d) == 12 + 12


def test_repeticao_das_outras_partidas(reps):
    assert (reps[FRACA].estado, reps[FRACA].estrelas, reps[FRACA].vidas) == ("won", 1, 9)
    perdida = reps[PERDE_NO_AMBIENTE]
    assert perdida.estado == "lost" and (perdida.feitas, perdida.invalidas) == (5, 1)
    assert all(d.estado == "lost" for a, d in reps.items() if d.resultado_humano == "lost")


def test_repeticao_e_deterministica(reps):
    outra = im.repetir_partida("level_02", im.PASTA_PARTIDAS / MELHOR_HUMANA)
    d = reps[MELHOR_HUMANA]
    for campo in ("grid", "globais", "mascaras", "acoes", "recompensas"):
        assert np.array_equal(getattr(d, campo), getattr(outra, campo)), campo


def test_demonstracoes_so_vitorias_com_estrelas_minimas():
    assert {d.arquivo for d in im.demonstracoes("level_02", estrelas_minimas=1)} == {MELHOR_HUMANA, FRACA}
    tres = im.demonstracoes("level_02", estrelas_minimas=3)
    assert [d.arquivo for d in tres] == [MELHOR_HUMANA]
    assert im.demonstracoes("level_02", estrelas_minimas=4) == []


def test_todas_as_acoes_das_demos_sao_permitidas_pela_mascara(reps):
    for d in reps.values():
        assert d.mascaras[np.arange(len(d)), d.acoes].all(), d.arquivo
        assert d.grid.shape[0] == d.globais.shape[0] == d.mascaras.shape[0] == len(d.recompensas) == len(d)


def test_recompensas_vem_do_ambiente_e_retorno_descontado(reps):
    d = reps[MELHOR_HUMANA]
    assert (d.recompensas[:-1] <= 0).all() and d.recompensas[-1] > 1.0  # a vitória +1 e +0,5/estrela
    g = d.retornos(0.5)
    assert g[-1] == pytest.approx(d.recompensas[-1])
    assert g[-2] == pytest.approx(d.recompensas[-2] + 0.5 * g[-1])
    assert d.retornos(1.0)[0] == pytest.approx(d.recompensas.sum())


def test_tensores_das_demos_por_fase_e_estrelas():
    grid, glob, mascara, acao = im.tensores_das_demos({"fase": "level_02", "estrelas_minimas": 3}, 0.999, "cpu")
    assert grid.shape[0] == glob.shape[0] == mascara.shape[0] == acao.shape[0] == 24
    with pytest.raises(ValueError):
        im.tensores_das_demos({"fase": "level_02", "estrelas_minimas": 4}, 0.999, "cpu")


# --- Clonagem de comportamento --------------------------------------------------------------------


def _rede_nova(rede=None):
    return criar_rede(AmbienteMonstervale("level_02"), TIPOS_POR_CELULA, **(rede or {}))


def _pesos(rede):
    return {k: v.clone() for k, v in rede.state_dict().items()}


def test_imitacao_e_deterministica_com_semente(reps):
    demo = [reps[MELHOR_HUMANA]]

    def treinar_uma():
        torch.manual_seed(5)
        rede = _rede_nova(REDE_PEQUENA)
        h = im.treinar_imitacao(rede, demo, epocas=5, taxa=1e-3, coef_valor=0.5, semente=3)
        return _pesos(rede), h

    (p1, h1), (p2, h2) = treinar_uma(), treinar_uma()
    assert h1 == h2 and all(torch.equal(p1[k], p2[k]) for k in p1)
    assert len(h1) == 5 and set(h1[0]) == {"epoca", "perda", "acuracia"}


def test_coef_valor_faz_o_valor_aprender_os_retornos_descontados(reps):
    demo = reps[MELHOR_HUMANA]
    gamma = 0.9
    alvo = torch.as_tensor(demo.retornos(gamma), dtype=torch.float32)
    grid, glob = torch.as_tensor(demo.grid), torch.as_tensor(demo.globais)

    def erro(rede):
        with torch.no_grad():
            return ((rede(grid, glob)[1] - alvo) ** 2).mean().item()

    torch.manual_seed(5)
    rede = _rede_nova(REDE_PEQUENA)
    antes = erro(rede)
    im.treinar_imitacao(rede, [demo], epocas=150, taxa=1e-2, coef_valor=1.0, gamma=gamma, semente=3)
    assert erro(rede) < 0.3 * antes


def test_coef_valor_mexe_so_na_cabeca_de_valor(reps):
    demo = [reps[MELHOR_HUMANA]]
    torch.manual_seed(5)
    sem, com = _rede_nova(REDE_PEQUENA), _rede_nova(REDE_PEQUENA)
    com.load_state_dict(sem.state_dict())
    antes = _pesos(sem)
    im.treinar_imitacao(sem, demo, epocas=3, coef_valor=0.0, semente=3)
    im.treinar_imitacao(com, demo, epocas=3, coef_valor=0.5, semente=3)
    cab = "cabeca_valor"
    assert all(torch.equal(antes[k], v) for k, v in sem.state_dict().items() if k.startswith(cab))  # sem valor: intacta
    assert any(not torch.equal(antes[k], v) for k, v in com.state_dict().items() if k.startswith(cab))


@pytest.fixture(scope="module")
def rede_imitada(reps):
    torch.manual_seed(1)
    rede = _rede_nova()
    demos = [reps[MELHOR_HUMANA]]
    historico = im.treinar_imitacao(rede, demos, epocas=300, taxa=1e-3, semente=1, parar_em_acuracia=1.0)
    return rede, demos, historico


def test_imitacao_leva_a_acuracia_nas_demos_a_100_por_cento(rede_imitada):
    rede, demos, historico = rede_imitada
    assert historico[-1]["epoca"] < 300  # chegou a 100% antes do limite
    assert historico[-1]["acuracia"] == 1.0
    assert im.acuracia(rede, demos) == 1.0  # conferida de novo, com a rede final
    assert historico[-1]["perda"] < historico[0]["perda"]


def test_gulosa_da_rede_imitada_reproduz_a_demo_3_estrelas(rede_imitada):
    rede, _, _ = rede_imitada
    r = im.jogar_gulosa(rede, "level_02")
    assert (r["estado"], r["estrelas"], r["vidas"]) == ("won", 3, 18)
    assert r["posicionou"]["mage"] >= 1 and r["melhorar"] >= 1


@pytest.fixture(scope="module", params=["level_02", "level_03", "level_04"])
def imitada_por_fase(request):
    """Rede imitada como em ferramentas/imitar.py (padrões), nas demos de 3★ de cada fase."""
    fase = request.param
    demos = im.demonstracoes(fase, estrelas_minimas=3)
    torch.manual_seed(1)
    rede = criar_rede(AmbienteMonstervale(fase), TIPOS_POR_CELULA)
    historico = im.treinar_imitacao(rede, demos, epocas=300, taxa=1e-3, semente=1, parar_em_acuracia=1.0)
    return fase, rede, demos, historico


def test_acuracia_real_apos_a_parada_e_100_por_cento_em_cada_fase(imitada_por_fase):
    # a parada antecipada tem que olhar a rede FINAL da época, não os pesos de antes de cada passo do otimizador
    _, rede, demos, historico = imitada_por_fase
    assert demos and historico[-1]["epoca"] < 300
    assert im.acuracia(rede, demos) == 1.0
    assert historico[-1]["acuracia"] == im.acuracia(rede, demos)  # o histórico guarda a acurácia real


def test_gulosa_da_rede_imitada_vence_3_estrelas_em_cada_fase(imitada_por_fase):
    fase, rede, demos, _ = imitada_por_fase
    r = im.jogar_gulosa(rede, fase)
    assert (r["estado"], r["estrelas"]) == ("won", 3)
    assert r["vidas"] >= 1 and r["vidas"] == max(d.vidas for d in demos)


# --- Perda auxiliar no PPO ----------------------------------------------------------------------


def _demo_mini_td(semente: int = 0, passos: int = 40) -> im.Demonstracao:
    """Demonstração 'humana' do mini-TD: sempre a primeira ação permitida (regra simples, aprendível)."""
    env = mt.MiniTD()
    env.reset(seed=semente)
    grids, globais, mascaras, acoes, recompensas = [], [], [], [], []
    for _ in range(passos):
        obs, mascara = env._obs(), env.action_masks()
        acao = int(np.flatnonzero(mascara)[0])
        grids.append(obs["grid"]), globais.append(obs["global"]), mascaras.append(mascara), acoes.append(acao)
        _, r, term, trunc, _ = env.step(acao)
        recompensas.append(r)
        if term or trunc:
            env.reset(seed=semente)
    return im.Demonstracao(
        arquivo="mini_td", grid=np.stack(grids), globais=np.stack(globais), mascaras=np.stack(mascaras),
        acoes=np.array(acoes, dtype=np.int64), recompensas=np.array(recompensas), estado="won", estrelas=3,
        vidas=20, feitas=passos, invalidas=0,
    )


@pytest.fixture
def arquivo_demos(tmp_path):
    caminho = tmp_path / "demos.pt"
    im.salvar_demos([_demo_mini_td()], caminho)
    return str(caminho)


def _config(tmp_path, **extra) -> ConfigPPO:
    base = dict(n_ambientes=3, passos_por_coleta=16, semente=1, pasta=str(tmp_path), rede=REDE_PEQUENA,
                dispositivo="cpu", total_passos=4 * 3 * 16)
    base.update(extra)
    return ConfigPPO(**base)


def _hash_pesos(rede) -> str:
    h = hashlib.sha256()
    for nome, v in rede.state_dict().items():
        h.update(nome.encode())
        h.update(v.cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _hash_historico(historico) -> str:
    chaves = sorted(k for k in historico[0] if k != "passos_por_segundo")
    return hashlib.sha256(json.dumps([[l.get(k) for k in chaves] for l in historico], default=str).encode()).hexdigest()


# Medidos no código de 1ced9b8 (antes da imitação): MiniTD, semente 1, 4 atualizações, 3 ambientes, 16 passos,
# rede pequena, CPU, síncrono, 1 thread do torch. Regenere (se o PyTorch mudar) rodando treinar com _config(pasta).
HASH_PESOS = "d4763bad72fc212c92165b91b36d7f44f425d8781e7c692ba73bb8945d2509cb"
HASH_HISTORICO = "4686a9f51d43c991647a98c93b8eb89effbf171a96a4b25a4299cc2d90c3d528"
HASH_RNG_TORCH = "192ec23d829337f421ff13bce90f8c23247f2f6a9a23cf7d2410b4fb99c3fbf5"
HASH_RNG_NUMPY = "1c58a76d4e060ff3f915bd2a252cbec8301e47193429c62d112b86f52ed6a117"


def test_coef_zero_e_bit_a_bit_o_comportamento_de_antes(tmp_path, uma_thread, arquivo_demos):
    # com coef 0 as demos nem são carregadas, mesmo que o caminho esteja na config
    for pasta, extra in (("a", {}), ("b", {"demos_imitacao": arquivo_demos, "imitacao_ate": 0.9})):
        rede, hist = treinar(mt.MiniTD, mt.TIPOS_POR_CELULA, _config(tmp_path / pasta, **extra))
        assert _hash_pesos(rede) == HASH_PESOS
        assert _hash_historico(hist) == HASH_HISTORICO
        assert all(not any(k.startswith("imitacao/") for k in h) for h in hist)
        assert hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest() == HASH_RNG_TORCH
        assert hashlib.sha256(np.random.get_state()[1].tobytes()).hexdigest() == HASH_RNG_NUMPY


def test_coef_positivo_muda_os_pesos_e_registra_metricas(tmp_path, uma_thread, arquivo_demos):
    base, _ = treinar(mt.MiniTD, mt.TIPOS_POR_CELULA, _config(tmp_path / "a"))
    rede, hist = treinar(mt.MiniTD, mt.TIPOS_POR_CELULA,
                         _config(tmp_path / "b", coef_imitacao=1.0, imitacao_ate=1.0, demos_imitacao=arquivo_demos))
    assert _hash_pesos(rede) != _hash_pesos(base)
    assert all(h["imitacao/coef"] > 0 and np.isfinite(h["imitacao/perda"]) for h in hist)
    assert all(0.0 <= h["imitacao/acuracia"] <= 1.0 for h in hist)
    # o RNG global do treino não é tocado pelo sorteio dos minilotes de demos
    assert hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest() == HASH_RNG_TORCH


def test_imitacao_no_ppo_aproxima_a_rede_das_demos(tmp_path, arquivo_demos):
    demo = im.carregar_demos(arquivo_demos)
    base = dict(total_passos=30 * 3 * 16, taxa_aprendizado=1e-3, anelar_taxa=False)
    sem, _ = treinar(mt.MiniTD, mt.TIPOS_POR_CELULA, _config(tmp_path / "a", **base))
    com, hist = treinar(mt.MiniTD, mt.TIPOS_POR_CELULA,
                        _config(tmp_path / "b", coef_imitacao=20.0, imitacao_ate=1.0, demos_imitacao=arquivo_demos, **base))
    assert im.acuracia(com, demo) > im.acuracia(sem, demo) + 0.2
    assert hist[-1]["imitacao/perda"] < hist[0]["imitacao/perda"]


def test_coef_decai_linearmente_ate_a_fracao_pedida(tmp_path, arquivo_demos):
    # 4 atualizações de 48 passos; imitacao_ate = 0.5 → zero em 96 passos (início da 3ª atualização)
    _, hist = treinar(mt.MiniTD, mt.TIPOS_POR_CELULA,
                      _config(tmp_path, coef_imitacao=0.8, imitacao_ate=0.5, demos_imitacao=arquivo_demos))
    assert [h["imitacao/coef"] for h in hist] == pytest.approx([0.8, 0.4, 0.0, 0.0])
    assert [("imitacao/perda" in h) for h in hist] == [True, True, False, False]  # coef 0: nada a calcular


def test_imitacao_e_deterministica(tmp_path, uma_thread, arquivo_demos):
    extra = dict(coef_imitacao=1.0, imitacao_ate=1.0, demos_imitacao=arquivo_demos)
    r1, h1 = treinar(mt.MiniTD, mt.TIPOS_POR_CELULA, _config(tmp_path / "a", **extra))
    r2, h2 = treinar(mt.MiniTD, mt.TIPOS_POR_CELULA, _config(tmp_path / "b", **extra))
    assert _hash_pesos(r1) == _hash_pesos(r2) and _hash_historico(h1) == _hash_historico(h2)


def test_retomar_preserva_a_imitacao(tmp_path, arquivo_demos):
    cfg = dict(coef_imitacao=0.8, imitacao_ate=1.0, demos_imitacao=arquivo_demos)

    def queda(rede, passo):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        treinar(mt.MiniTD, mt.TIPOS_POR_CELULA, _config(tmp_path, salvar_a_cada=1, avaliar_a_cada=3, **cfg),
                avaliacao=queda)
    salva = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert salva["coef_imitacao"] == 0.8 and salva["demos_imitacao"] == arquivo_demos  # vai na config gravada
    # como faz treinar_fase.py --retomar: a ConfigPPO sai da config salva
    retomada = ConfigPPO(**{**salva, "pasta": str(tmp_path)})
    _, hist = treinar(mt.MiniTD, mt.TIPOS_POR_CELULA, retomada, retomar=True)
    assert [h["atualizacao"] for h in hist] == [3, 4]
    # retomou do passo 96 de 192: o coef já tinha caído pela metade
    assert [h["imitacao/coef"] for h in hist] == pytest.approx([0.4, 0.2])


def test_coef_positivo_sem_demos_da_erro(tmp_path):
    with pytest.raises(ValueError, match="demos_imitacao"):
        treinar(mt.MiniTD, mt.TIPOS_POR_CELULA, _config(tmp_path, coef_imitacao=0.5))


# --- ferramentas/imitar.py e treinar_fase.py (pela linha de comando) ------------------------------------

RAIZ = Path(__file__).resolve().parent.parent


def _ferramenta(nome):
    sys.path.insert(0, str(RAIZ / "ferramentas"))
    try:
        return __import__(nome)
    finally:
        sys.path.pop(0)


def test_imitar_com_a_mesma_semente_salva_a_mesma_rede(tmp_path, monkeypatch):
    script = _ferramenta("imitar")
    monkeypatch.setattr(script, "RAIZ", tmp_path)
    redes = []
    for nome in ("a", "b"):
        monkeypatch.setattr(sys, "argv", ["x", "--fase", "level_02", "--nome", nome, "--epocas", "2", "--semente", "4"])
        torch.manual_seed(len(redes) + 100)  # estado global diferente: só a --semente pode valer
        script.principal()
        redes.append(torch.load(tmp_path / "resultados" / "treinos" / nome / "rede_imitada.pt", weights_only=False))
    a, b = redes[0]["rede"], redes[1]["rede"]
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    assert (tmp_path / "resultados" / "treinos" / "a" / "imitacao.json").exists()


def test_treinar_fase_grava_e_retoma_as_flags_de_imitacao(tmp_path, monkeypatch):
    import monstervale_ia.ppo as ppo
    script = _ferramenta("treinar_fase")
    monkeypatch.setattr(script, "RAIZ", tmp_path)
    configs = []

    def falso_treinar(fabrica, tipos, config, avaliacao=None, retomar=False):
        configs.append(config)
        return None, []

    monkeypatch.setattr(ppo, "treinar", falso_treinar)
    monkeypatch.setattr(sys, "argv", ["x", "--fase", "level_02", "--nome", "t", "--passos", "10",
                                      "--imitacao-coef", "0.5", "--imitacao-ate", "0.3", "--imitacao-estrelas", "1"])
    script.principal()
    c = configs[-1]
    assert (c.coef_imitacao, c.imitacao_ate) == (0.5, 0.3)
    assert c.demos_imitacao == {"fase": "level_02", "estrelas_minimas": 1}
    pasta = tmp_path / "resultados" / "treinos" / "t"
    # treinar() de verdade grava o config.json; o falso não: grava-se a mesma coisa à mão
    (pasta / "config.json").write_text(json.dumps(asdict(c)), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["x", "--nome", "t", "--retomar", "--imitacao-coef", "0.9"])
    script.principal()
    r = configs[-1]
    assert (r.coef_imitacao, r.imitacao_ate) == (0.5, 0.3)
    assert r.demos_imitacao == {"fase": "level_02", "estrelas_minimas": 1}


def test_treinar_fase_sem_flag_de_imitacao_deixa_desligada(tmp_path, monkeypatch):
    import monstervale_ia.ppo as ppo
    script = _ferramenta("treinar_fase")
    monkeypatch.setattr(script, "RAIZ", tmp_path)
    configs = []
    monkeypatch.setattr(ppo, "treinar", lambda fabrica, tipos, config, **kw: configs.append(config) or (None, []))
    monkeypatch.setattr(sys, "argv", ["x", "--fase", "level_02", "--nome", "t", "--passos", "10"])
    script.principal()
    assert configs[-1].coef_imitacao == 0.0 and configs[-1].demos_imitacao is None
