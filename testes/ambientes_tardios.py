"""Ambiente falso com partidas "tardias" para testar o coletor e as métricas. NÃO importe torch aqui (o filho importa este módulo)."""

from __future__ import annotations

from monstervale_ia.mini_td import MiniTD, _estrelas


class ComTardia(MiniTD):
    """Mini-TD em que toda terceira partida (a 3ª, 6ª...) finge ter começado de um instantâneo.

    O info tem as mesmas chaves do AmbienteMonstervale: inicio_tardio (bool), onda_inicial e estrelas
    (só no fim de uma vitória, como no ambiente real).
    """

    def __init__(self) -> None:
        super().__init__()
        self.partidas = 0
        self._tardia = False

    def reset(self, *, seed=None, options=None):
        self.partidas += 1
        self._tardia = self.partidas % 3 == 0
        return super().reset(seed=seed, options=options)

    def _info(self) -> dict:
        info = super()._info()
        info["estrelas"] = _estrelas(self.vidas) if self.vidas > 0 and self.onda >= 3 else 0
        info["inicio_tardio"] = self._tardia
        info["onda_inicial"] = 2 if self._tardia else 1
        return info
