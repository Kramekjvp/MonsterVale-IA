"""Etapa D: repetição do plano, avaliação e busca (rápidos; o teste com o Godot fica em test_busca_godot.py)."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from monstervale_ia.ambiente import ACAO_CHAMAR, ACAO_ESPERAR, AmbienteMonstervale
from monstervale_ia.busca import (
    PARAMETROS_PADRAO,
    avaliar_planos,
    buscar,
    exportar,
    nota_de,
    repetir_plano,
)
from monstervale_ia.dados_jogo import carregar_catalogo, carregar_fase
from monstervale_ia.imitacao import carregar_demos
from monstervale_ia.plano import Contexto, compor, decompor, mutar, validar_plano
from monstervale_ia.roteiro import executar
from monstervale_ia.simulacao import Simulacao

RAIZ = Path(__file__).resolve().parent.parent
GULOSA = RAIZ / "resultados" / "c2" / "level_01_partida_gulosa.json"
FASE = "level_01"


@pytest.fixture(scope="module")
def semente():
    return json.loads(GULOSA.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def rep(semente):
    return repetir_plano(FASE, semente, gravar_demo=True, gravar_relatorio=True)


def test_repeticao_e_deterministica(semente):
    a = repetir_plano(FASE, semente, gravar_demo=True)
    b = repetir_plano(FASE, semente, gravar_demo=True)
    assert a.resultado == b.resultado
    assert np.array_equal(a.demo.acoes, b.demo.acoes)
    assert np.array_equal(a.demo.grid, b.demo.grid)
    assert nota_de(a.resultado) == nota_de(b.resultado)


def test_gravar_nao_muda_o_resultado(semente, rep):
    assert repetir_plano(FASE, semente).resultado == rep.resultado


def test_gulosa_da_rede_repete_perto_do_original(rep):
    r = rep.resultado
    assert r.estado == "won" and r.vidas == 20 and r.estrelas == 3
    assert r.quadros / 3600 < 4.3  # a gulosa original leva 3,74 min


def test_demo_tem_acoes_permitidas_pela_mascara(rep):
    d = rep.demo
    assert d.estado == "won" and len(d) > 10
    assert d.mascaras[np.arange(len(d)), d.acoes].all()
    assert ACAO_CHAMAR in d.acoes and ACAO_ESPERAR in d.acoes


def test_relatorio_do_plano_e_um_plano_valido_e_idempotente(rep):
    ctx = Contexto.de_fase(FASE)
    relatorio = rep.relatorio
    assert validar_plano(relatorio, ctx) == []
    de_novo = repetir_plano(FASE, relatorio)
    assert nota_de(de_novo.resultado) == nota_de(rep.resultado)


def test_acao_invalida_vira_pendente_e_nao_quebra(semente):
    ctx = Contexto.de_fase(FASE)
    acoes, atrasos = decompor(semente, ctx)
    # melhora uma célula que só será ocupada tarde, e uma que nunca é: ambas sobram pendentes
    plano = compor(FASE, acoes, atrasos, ctx)
    plano["actions"].append({"time": 0.0, "action": "upgrade", "unit": "archer", "cell": [1, 1], "level": 2,
                             "gold_after": 0, "wave": 0})
    r = repetir_plano(FASE, plano).resultado
    assert r.estado in ("won", "lost")
    assert r.pendentes >= 1


def test_chamada_com_campo_limpo_e_a_mais_lenta(semente):
    """Zerar todas as sobreposições (atrasos None) não pode ser mais rápido que a gulosa sobreposta."""
    ctx = Contexto.de_fase(FASE)
    acoes, atrasos = decompor(semente, ctx)
    limpo = compor(FASE, acoes, [None] * len(atrasos), ctx)
    assert repetir_plano(FASE, limpo).resultado.quadros >= repetir_plano(FASE, semente).resultado.quadros


@pytest.mark.lento
def test_avaliar_planos_em_paralelo_igual_ao_serial(semente):
    ctx = Contexto.de_fase(FASE)
    rng = np.random.default_rng(3)
    base = compor(FASE, *decompor(semente, ctx), ctx)
    planos = [base] + [mutar(base, rng, ctx) for _ in range(5)]
    serial = [nota_de(repetir_plano(FASE, p).resultado) for p in planos]
    assert avaliar_planos(FASE, planos, PARAMETROS_PADRAO, processos=2) == serial


def test_busca_minuscula_nunca_piora_e_grava_tudo(tmp_path, semente):
    saida = tmp_path / "busca"
    inicial = nota_de(repetir_plano(FASE, semente).resultado)
    r = buscar(FASE, [semente], saida, minutos=5.0, processos=1, semente=1, max_avaliacoes=8, lote=4,
               prioridade=False)
    assert r["nota"] >= inicial
    assert r["avaliacoes"] >= 8
    for nome in ("melhor_plano.json", "melhor_demo.pt", "historico.csv", "config.json"):
        assert (saida / nome).exists(), nome
    linhas = list(csv.DictReader((saida / "historico.csv").open(encoding="utf-8")))
    notas = [tuple(json.loads(l["nota"])) for l in linhas]
    assert notas and notas == sorted(notas)  # cada linha do histórico é uma melhora
    config = json.loads((saida / "config.json").read_text(encoding="utf-8"))
    assert config["parametros"] == PARAMETROS_PADRAO
    # o melhor plano exportado, repetido, dá o mesmo resultado
    plano = json.loads((saida / "melhor_plano_busca.json").read_text(encoding="utf-8"))
    assert nota_de(repetir_plano(FASE, plano, config["parametros"]).resultado) == r["nota"]
    # a demo do melhor plano tem ações permitidas pela máscara
    demo = carregar_demos(saida / "melhor_demo.pt")[0]
    assert demo.mascaras[np.arange(len(demo)), demo.acoes].all()
    assert (demo.estado, demo.vidas) == ("won", r["vidas"])


@pytest.mark.lento
def test_busca_com_mesma_semente_e_avaliacoes_repete(tmp_path, semente):
    a = buscar(FASE, [semente], tmp_path / "a", minutos=5.0, processos=2, semente=5, max_avaliacoes=18, lote=6, prioridade=False)
    b = buscar(FASE, [semente], tmp_path / "b", minutos=5.0, processos=2, semente=5, max_avaliacoes=18, lote=6, prioridade=False)
    assert a["nota"] == b["nota"]

    def sem_data(pasta):
        plano = json.loads((pasta / "melhor_plano.json").read_text(encoding="utf-8"))
        plano.pop("started_at")
        return plano

    assert sem_data(tmp_path / "a") == sem_data(tmp_path / "b")


def test_ambiente_padrao_para_a_demo():
    env = AmbienteMonstervale(FASE, decidir_no_surgimento=True, decidir_por_ouro=True, **PARAMETROS_PADRAO)
    assert env.decidir_por_ouro


def test_permitida_igual_a_mascara_do_ambiente():
    from monstervale_ia.agentes import heuristico
    from monstervale_ia.busca import _permitida, criar_ambiente

    env = criar_ambiente(FASE)
    env.reset(seed=0)
    rng = np.random.default_rng(0)
    escolher = heuristico(None)
    amostra = np.random.default_rng(1)
    for _ in range(120):
        mascara = env.action_masks()
        for a in np.concatenate([np.flatnonzero(mascara)[:20], amostra.integers(0, len(mascara), 60)]):
            assert _permitida(env, int(a)) == bool(mascara[a]), a
        acao = escolher(env, rng)
        if not mascara[acao]:
            acao = ACAO_ESPERAR if env._meio_de_onda else ACAO_CHAMAR
        _, _, term, trunc, _ = env.step(acao)
        if term or trunc:
            break


# --- Etapa D, correção: ondas sobrepostas e nota lexicográfica -------------------------------------------

REF_SOBREPOSTO = RAIZ / "testes" / "referencias" / "sobreposto.json"
MELHOR_BUSCA = RAIZ / "resultados" / "d" / "level_01" / "melhor_plano_busca.json"


def _resultado(**kw):
    from monstervale_ia.busca import Resultado
    base = dict(estado="won", estrelas=3, vidas=20, quadros=1000, ouro=100, ondas=10, aplicadas=10, pendentes=0)
    base.update(kw)
    return Resultado(**base)


def test_nota_de_ordem_lexicografica():
    def nota(**kw):
        return nota_de(_resultado(**kw))

    assert nota() > nota(estado="lost")
    assert nota(estrelas=3) > nota(estrelas=2, vidas=20, quadros=1)
    assert nota(vidas=20) > nota(vidas=19, quadros=1)
    assert nota(quadros=900) > nota(quadros=1000, ouro=10**6)
    assert nota(ouro=101) > nota(ouro=100)


def test_decompor_ondas_sobrepostas_le_o_maior_cleared_at():
    ctx = Contexto.de_fase(FASE)
    ondas = [
        {"started_at": 0.0, "cleared_at": 100.0},  # onda 1 ainda em campo
        {"started_at": 10.0, "cleared_at": 30.0},  # onda 2 termina antes da 1
        {"started_at": 40.0, "cleared_at": None},  # onda 3 começa com a onda 1 em campo
    ]
    _, atrasos = decompor({"waves": ondas, "actions": []}, ctx)
    assert atrasos[3] == 30.0  # sobreposta: não é campo limpo


def _conferir_idempotencia(plano, ctx):
    rep = repetir_plano(FASE, plano, gravar_relatorio=True)
    n0 = nota_de(rep.resultado)
    assert nota_de(repetir_plano(FASE, rep.relatorio).resultado) == n0
    acoes, atrasos = decompor(rep.relatorio, ctx)
    refeito = compor(FASE, acoes, atrasos, ctx)
    assert nota_de(repetir_plano(FASE, refeito).resultado) == n0


def test_idempotencia_plano_sobreposto():
    ctx = Contexto.de_fase(FASE)
    _conferir_idempotencia(json.loads(REF_SOBREPOSTO.read_text(encoding="utf-8")), ctx)


def test_idempotencia_melhor_plano_mutado():
    ctx = Contexto.de_fase(FASE)
    rng = np.random.default_rng(7)
    p = json.loads(MELHOR_BUSCA.read_text(encoding="utf-8"))
    for _ in range(4):
        p = mutar(p, rng, ctx)
    _conferir_idempotencia(p, ctx)


@pytest.mark.lento
def test_canonico_nunca_difere_em_60_planos_mutados():
    ctx = Contexto.de_fase(FASE)
    bases = [json.loads(p.read_text(encoding="utf-8")) for p in (GULOSA, MELHOR_BUSCA)]
    rng = np.random.default_rng(123)
    for k in range(60):
        p = bases[k % 2]
        for _ in range(int(rng.integers(1, 9))):
            p = mutar(p, rng, ctx)
        rep = repetir_plano(FASE, p, gravar_relatorio=True)
        assert nota_de(repetir_plano(FASE, rep.relatorio).resultado) == nota_de(rep.resultado), k


# --- Prioridade de ataque ----------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def plano_com_prioridade(semente):
    ctx = Contexto.de_fase(FASE)
    rng = np.random.default_rng(5)
    plano = compor(FASE, *decompor(semente, ctx), ctx)
    for _ in range(40):
        plano = mutar(plano, rng, ctx, nome="trocar_prioridade")
    assert any(a["action"] == "priority" for a in plano["actions"])
    return plano


def _cliques(plano):
    return sum(a["action"] == "priority" for a in plano["actions"])


def test_semente_sem_prioridade_continua_dando_a_mesma_nota(semente):
    r = repetir_plano(FASE, semente, gravar_roteiro=True).resultado
    assert (r.estado, r.estrelas, r.vidas, r.ouro, r.quadros, r.pendentes) == ("won", 3, 20, 121, 13474, 0)
    assert repetir_plano(FASE, semente).prioridades == 0


def test_plano_com_prioridade_repete_igual_e_aplica_todos_os_cliques(plano_com_prioridade):
    a = repetir_plano(FASE, plano_com_prioridade, gravar_roteiro=True)
    b = repetir_plano(FASE, plano_com_prioridade, gravar_roteiro=True)
    assert a.resultado == b.resultado and a.roteiro == b.roteiro
    assert a.prioridades == _cliques(plano_com_prioridade) > 0
    assert a.resultado.pendentes == 0
    # a prioridade muda a partida de verdade (senão o teste não prova nada)
    sem = [x for x in plano_com_prioridade["actions"] if x["action"] != "priority"]
    base = repetir_plano(FASE, {**plano_com_prioridade, "actions": sem}).resultado
    assert (base.vidas, base.quadros, base.ouro) != (a.resultado.vidas, a.resultado.quadros, a.resultado.ouro)


def test_relatorio_com_prioridade_e_idempotente(plano_com_prioridade):
    rep = repetir_plano(FASE, plano_com_prioridade, gravar_relatorio=True)
    assert validar_plano(rep.relatorio, Contexto.de_fase(FASE)) == []
    assert _cliques(rep.relatorio) == rep.prioridades
    de_novo = repetir_plano(FASE, rep.relatorio, gravar_relatorio=True)
    assert de_novo.resultado == rep.resultado
    assert de_novo.relatorio["actions"] == rep.relatorio["actions"]


def test_roteiro_do_plano_repete_a_partida_no_simulador(plano_com_prioridade):
    rep = repetir_plano(FASE, plano_com_prioridade, gravar_roteiro=True)
    catalogo = carregar_catalogo()
    sim = Simulacao(catalogo, carregar_fase(FASE))
    sim.registrar_eventos = False
    obtido = executar(sim, rep.roteiro, sorted(catalogo["monsters"]), rep.resultado.quadros + 60)
    assert all(obtido["results"])  # nenhuma ação do roteiro falha
    assert (sim.estado, sim.vidas, sim.ouro) == (rep.resultado.estado, rep.resultado.vidas, rep.resultado.ouro)
    assert obtido["prints"][-1][0] == rep.resultado.quadros - 1
    assert [a[1] for a in rep.roteiro].count("priority") == rep.prioridades


def test_prioridade_sem_unidade_na_celula_fica_pendente(semente):
    ctx = Contexto.de_fase(FASE)
    plano = compor(FASE, *decompor(semente, ctx), ctx)
    livre = next(c for c in ctx.construiveis if all(list(c) != a["cell"] for a in plano["actions"]))
    plano["actions"].append({"time": 0.0, "action": "priority", "unit": "archer", "cell": list(livre), "level": 1,
                             "gold_after": 0, "wave": 0})
    r = repetir_plano(FASE, plano)
    assert r.resultado.pendentes == 1 and r.prioridades == 0
    base = repetir_plano(FASE, semente).resultado
    assert (r.resultado.vidas, r.resultado.quadros, r.resultado.ouro) == (base.vidas, base.quadros, base.ouro)


def test_exportar_plano_com_prioridade_grava_roteiro_e_pula_a_demo(tmp_path, plano_com_prioridade):
    saida = tmp_path / "e"
    with pytest.warns(UserWarning, match="prioridade"):
        canonico, resultado = exportar(FASE, plano_com_prioridade, PARAMETROS_PADRAO, saida)
    assert (saida / "melhor_roteiro.json").exists() and (saida / "melhor_plano_busca.json").exists()
    assert not (saida / "melhor_plano.json").exists() and not (saida / "melhor_demo.pt").exists()
    roteiro = json.loads((saida / "melhor_roteiro.json").read_text(encoding="utf-8"))["melhor_roteiro"]
    assert roteiro["level"] == FASE and roteiro["esperado"]["vidas"] == resultado.vidas
    assert nota_de(repetir_plano(FASE, canonico).resultado) == nota_de(resultado)


def test_exportar_plano_sem_prioridade_continua_no_formato_do_jogo(tmp_path, semente):
    saida = tmp_path / "e"
    saida.mkdir()
    (saida / "melhor_roteiro.json").write_text("{}", encoding="utf-8")  # sobra de um melhor anterior
    exportar(FASE, semente, PARAMETROS_PADRAO, saida)
    assert (saida / "melhor_plano.json").exists() and (saida / "melhor_demo.pt").exists()
    assert not (saida / "melhor_roteiro.json").exists()


def test_busca_sem_prioridade_nunca_usa_prioridade(tmp_path, semente):
    r = buscar(FASE, [semente], tmp_path / "b", minutos=5.0, processos=1, semente=2, max_avaliacoes=24, lote=4,
               prioridade=False, mostrar=lambda *_: None)
    assert r["cliques_prioridade"] == 0 and r["prioridade"] is False
    config = json.loads((tmp_path / "b" / "config.json").read_text(encoding="utf-8"))
    assert config["prioridade"] is False
