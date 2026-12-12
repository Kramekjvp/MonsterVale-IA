"""Ambientes falsos para testar o coletor assíncrono. NÃO importe torch aqui (o filho importa este módulo)."""

from __future__ import annotations

import os

from monstervale_ia.mini_td import MiniTD


class MorreNoPasso(MiniTD):
    """Mata o processo sem aviso no n-ésimo step (como o Windows matando por falta de memória)."""

    def __init__(self, passo_fatal: int = 3) -> None:
        super().__init__()
        self.passo_fatal = passo_fatal
        self.passos = 0

    def step(self, acao):
        self.passos += 1
        if self.passos >= self.passo_fatal:
            os._exit(3)
        return super().step(acao)


class FalhaNoPasso(MiniTD):
    def step(self, acao):
        raise ValueError("falha de mentira no step")


def fabrica_que_levanta():
    raise ValueError("falha de mentira na criação")


def fabrica_que_morre():
    os._exit(5)


class ComComposicao(MiniTD):
    """Mini-TD que finge ter composição: o descritor da chamada é 3 (ou 7 nas partidas ímpares)."""

    composicao_chamada = -1

    def __init__(self) -> None:
        super().__init__()
        self.partidas = 0

    def step(self, acao):
        from monstervale_ia.mini_td import ACAO_CHAMAR

        chamou = int(acao) == ACAO_CHAMAR
        self.composicao_chamada = (3 if self.partidas % 2 == 0 else 7) if chamou else -1
        resultado = super().step(acao)
        if resultado[2] or resultado[3]:
            self.partidas += 1
        return resultado
