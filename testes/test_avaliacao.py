"""Avaliação (M4): variante perturbada, resumo de resultados e régua humana."""

from functools import partial

from monstervale_ia.agentes import aleatorio, heuristico
from monstervale_ia.avaliacao import avaliar, estrelas_por_vidas, melhor_humano, perturbar_fase
from monstervale_ia.dados_jogo import carregar_fase


def test_perturbacao_e_reproduzivel_e_so_mexe_nas_ondas():
    fase = carregar_fase("level_03")
    a, b, c = perturbar_fase(fase, 7), perturbar_fase(fase, 7), perturbar_fase(fase, 8)
    assert a == b and a != c
    assert fase["waves"][0]["groups"][0]["interval"] == carregar_fase("level_03")["waves"][0]["groups"][0]["interval"]
    for chave in ("routes", "buildable", "classes", "start_gold", "lives"):
        assert a[chave] == fase[chave]


def test_perturbacao_respeita_os_limites():
    fase = carregar_fase("level_05")
    for semente in range(20):
        nova = perturbar_fase(fase, semente)
        for onda_a, onda_b in zip(fase["waves"], nova["waves"]):
            for ga, gb in zip(onda_a["groups"], onda_b["groups"]):
                assert gb["count"] >= 1 and abs(gb["count"] - ga["count"]) <= 1
                assert 0.9 * ga["interval"] <= gb["interval"] <= 1.1 * ga["interval"]
                assert gb["monster"] == ga["monster"]


def test_avaliar_resume_as_partidas():
    r = avaliar("level_01", "heurístico", heuristico, [0])
    assert (r.partidas, r.vitorias, r.vidas_media) == (1, 1.0, 15.0)
    r = avaliar("level_01", "aleatório", partial(aleatorio, 0.3), [0, 1, 2])
    assert r.partidas == 3 and r.vitorias == 0.0


def test_melhor_humano_e_estrelas():
    assert estrelas_por_vidas(18) == 3 and estrelas_por_vidas(17) == 2 and estrelas_por_vidas(9) == 1
    humano = melhor_humano("level_01")
    assert humano["estrelas"] == 3 and humano["vidas"] == 20


# --- Avaliação de uma rede (M6) ---------------------------------------------------------

import json
import pickle
from dataclasses import asdict

import pytest
import torch

from monstervale_ia.agente_rede import (
    carregar_rede, criar_agente, criterio_dominada, exportar_partida_gulosa, fabrica_agente,
)
from monstervale_ia.agentes import jogar
from monstervale_ia.ambiente import TIPOS_POR_CELULA, AmbienteMonstervale
from monstervale_ia.avaliacao import ambiente
from monstervale_ia.ppo import ConfigPPO, criar_rede


@pytest.fixture(scope="module")
def rede_pt(tmp_path_factory):
    torch.manual_seed(0)
    config = ConfigPPO(rede={"largura": 8, "camadas": 2, "oculta": 8})
    rede = criar_rede(AmbienteMonstervale("level_01"), TIPOS_POR_CELULA, **config.rede)
    caminho = tmp_path_factory.mktemp("rede") / "rede.pt"
    torch.save({"rede": rede.state_dict(), "config": asdict(config)}, caminho)
    return caminho


def _jogar_registrando(caminho, gulosa, semente):
    agente = criar_agente(str(caminho), "level_01", gulosa)
    acoes = []

    def espiao(env, rng):
        a = agente(env, rng)
        assert env.action_masks()[a]
        acoes.append(a)
        return a

    return jogar(ambiente("level_01"), espiao, semente), acoes


def test_carregar_rede_em_modo_de_avaliacao(rede_pt):
    assert not carregar_rede(rede_pt, "level_01").training


def test_agente_so_escolhe_acoes_validas_e_gulosa_e_deterministica(rede_pt):
    r1, a1 = _jogar_registrando(rede_pt, True, 0)
    r2, a2 = _jogar_registrando(rede_pt, True, 0)
    assert a1 == a2 and r1 == r2


def test_sorteada_repete_com_a_mesma_semente(rede_pt):
    _, a1 = _jogar_registrando(rede_pt, False, 3)
    _, a2 = _jogar_registrando(rede_pt, False, 3)
    _, a3 = _jogar_registrando(rede_pt, False, 4)
    assert a1 == a2 and a1 != a3


def test_criterio_devolve_a_estrutura(rede_pt):
    gulosa, sorteada, veredito = criterio_dominada(rede_pt, "level_01", sementes=[0, 1])
    assert gulosa.partidas == 1 and sorteada.partidas == 2
    assert 0 <= veredito.tres_estrelas_sorteada <= 1 and veredito.minimo == 0.8
    assert veredito.dominada is False  # rede aleatória não domina
    assert hasattr(gulosa, "ouro_medio")


def test_criterio_com_processos(rede_pt):
    _, sorteada, _ = criterio_dominada(rede_pt, "level_01", processos=2, sementes=[0, 1, 2, 3])
    _, sequencial, _ = criterio_dominada(rede_pt, "level_01", processos=1, sementes=[0, 1, 2, 3])
    assert sorteada.partidas == 4 and sorteada == sequencial


def test_fabrica_e_serializavel(rede_pt):
    pickle.loads(pickle.dumps(fabrica_agente(rede_pt, "level_01", True)))


def test_exporta_a_partida_gulosa(rede_pt, tmp_path):
    destino = exportar_partida_gulosa(rede_pt, "level_01", tmp_path / "partida.json")
    assert destino.exists() and json.loads(destino.read_text(encoding="utf-8"))


# --- Métricas da etapa C ----------------------------------------------------------------

import numpy as np

from monstervale_ia.avaliacao import CABECALHO, Resultado, resumir, veredito_etapa_c


def _resumo(estado="won", vidas=20, quadro=3600, ouro=10):
    return {"estado": estado, "estrelas": 3, "vidas": vidas, "onda": 5, "retorno": 1.0, "quadro": quadro, "ouro": ouro}


def test_resumir_perfeitas_e_desvio_dos_minutos():
    resumos = [
        _resumo(vidas=20, quadro=3600),  # perfeita, 1 min
        _resumo(vidas=19, quadro=7200),  # venceu perdendo vida, 2 min
        _resumo(estado="lost", vidas=20, quadro=10800),  # perdeu: não conta, 3 min
        _resumo(vidas=20, quadro=3600),  # perfeita, 1 min
    ]
    r = resumir("level_01", "x", resumos)  # level_01 começa com 20 vidas
    assert r.perfeitas == 0.5
    assert r.minutos_medio == pytest.approx(1.75)
    assert r.minutos_desvio == pytest.approx(float(np.std([1, 2, 3, 1])))


def test_resultado_tem_as_colunas_novas_na_tabela():
    assert "Sem perder vidas" in CABECALHO and "Minutos (dp)" in CABECALHO and "Ouro sobrando" in CABECALHO
    linha = resumir("level_01", "x", [_resumo(ouro=40)]).linha()
    assert linha.count("|") == CABECALHO.splitlines()[0].count("|")
    assert "100%" in linha and "40" in linha


def _res(vit=1.0, tres=1.0, vidas=20.0, minutos=10.0):
    return {"vitorias": vit, "tres_estrelas": tres, "vidas_media": vidas, "minutos_medio": minutos}


REF_G, REF_S = _res(vidas=19.0, minutos=10.0), _res(vit=1.0, tres=0.89, vidas=18.3)


def test_veredito_passa_com_a_mesma_rede_e_nao_cumpre_a_meta():
    v = veredito_etapa_c(REF_G, REF_S, REF_G, REF_S)
    assert v["portao"] is True and v["meta_c1"] is False and v["variacao_minutos_pct"] == 0.0


def test_veredito_meta_c1_exige_90_por_cento_e_portao():
    assert veredito_etapa_c(REF_G, REF_S, _res(vidas=19, minutos=9.0), REF_S)["meta_c1"] is True
    assert veredito_etapa_c(REF_G, REF_S, _res(vidas=19, minutos=9.01), REF_S)["meta_c1"] is False
    v = veredito_etapa_c(REF_G, REF_S, _res(vidas=18, minutos=5.0), REF_S)  # rápida, mas perdeu vida
    assert v["portao"] is False and v["meta_c1"] is False
    assert v["variacao_minutos_pct"] == pytest.approx(-50.0)


@pytest.mark.parametrize("gulosa,sorteada,passa", [
    (_res(vidas=19), _res(tres=0.84, vit=1.0), True),  # exatamente -5 pp
    (_res(vidas=19), _res(tres=0.83, vit=1.0), False),  # além de -5 pp
    (_res(vidas=18), REF_S, False),  # gulosa com menos vidas
    (_res(vit=0.0, tres=0.0, vidas=0), REF_S, False),  # gulosa perdeu
    (_res(tres=0.0, vidas=19), REF_S, False),  # gulosa sem 3 estrelas
    (_res(vidas=19), _res(tres=0.89, vit=0.99), True),  # -1 pp de vitórias: tolerado
    (_res(vidas=19), _res(tres=0.89, vit=0.98), False),  # -2 pp
])
def test_veredito_portao_condicao_a_condicao(gulosa, sorteada, passa):
    assert veredito_etapa_c(REF_G, REF_S, gulosa, sorteada)["portao"] is passa


def test_veredito_piso_de_80_por_cento_na_sorteada():
    ref_s = _res(tres=0.70)  # referência abaixo do piso: vale 80%
    assert veredito_etapa_c(REF_G, ref_s, REF_G, _res(tres=0.80))["portao"] is True
    assert veredito_etapa_c(REF_G, ref_s, REF_G, _res(tres=0.79))["portao"] is False


def test_veredito_aceita_referencia_sem_campos_novos():
    # os avaliacao.json antigos não têm perfeitas nem minutos_desvio
    assert "perfeitas" not in REF_G and "minutos_desvio" not in REF_G
    nova = asdict(resumir("level_01", "x", [_resumo(vidas=20)]))
    assert veredito_etapa_c(REF_G, REF_S, nova, nova)["portao"] is True


def test_json_antigo_sem_campos_novos_mostra_traco():
    antigo = {
        "fase": "level_01", "agente": "x", "partidas": 1, "vitorias": 1.0, "tres_estrelas": 1.0,
        "estrelas_media": 3.0, "vidas_media": 20.0, "onda_media": 12.0, "retorno_medio": 2.5, "minutos_medio": 7.0,
    }
    linha = Resultado(**antigo).linha()
    assert linha.count("|") == CABECALHO.splitlines()[0].count("|")
    assert linha.count("—") == 3 and "±" not in linha  # sem perfeitas, ouro e chamadas no meio; sem desvio
    novo = resumir("level_01", "x", [_resumo(ouro=0)]).linha()
    assert novo.count("—") == 1 and "± 0.0" in novo  # só as chamadas no meio (nenhuma, sem o campo)  # zero verdadeiro continua aparecendo


def test_tabela_das_linhas_de_base_alinha_a_linha_do_humano():
    import importlib.util

    from monstervale_ia.avaliacao import RAIZ
    spec = importlib.util.spec_from_file_location("linhas_de_base", RAIZ / "ferramentas" / "linhas_de_base.py")
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    ncols = CABECALHO.splitlines()[0].count("|")
    linhas = [ln for ln in modulo.tabela().splitlines() if ln.startswith("|")]
    assert any("melhor humano" in ln for ln in linhas)
    for ln in linhas:
        assert ln.count("|") == ncols, ln
