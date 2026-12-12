"""Ambiente falso com partidas "tardias" para testar o coletor e as métricas. NÃO importe torch aqui (o filho importa este módulo)."""

from __future__ import annotations

from monstervale_ia.mini_td import MiniTD, _estrelas


class ComTardia(MiniTD):
    """Mini-TD em que toda terceira partida (a 3ª, 6ª...) finge ter começado de um instantâneo.

    O info tem as mesmas chaves do AmbienteMonstervale: inicio_tardio (bool), onda_inicial e estrelas
    (só no fim de uma vitória, como no ambiente real).
    """

    # Registro independente do coletor: uma entrada (tardia?) por partida FECHADA, em ordem (só no mesmo processo).
    fechadas: list[bool] = []
    # Marcas que deixam as tardias distinguíveis nas médias: onda e retorno bem acima dos das completas.
    DESLOCA_ONDA = 50
    BONUS_RETORNO = 1000.0

    def __init__(self) -> None:
        super().__init__()
        self.partidas = 0
        self._tardia = False

    def reset(self, *, seed=None, options=None):
        self.partidas += 1
        self._tardia = self.partidas % 3 == 0
        return super().reset(seed=seed, options=options)

    def step(self, acao):
        obs, r, term, trunc, info = super().step(acao)
        if term or trunc:
            ComTardia.fechadas.append(self._tardia)
            if self._tardia:
                r += self.BONUS_RETORNO
        return obs, r, term, trunc, info

    def _info(self) -> dict:
        info = super()._info()
        if self._tardia:
            info["onda"] = info["onda"] + self.DESLOCA_ONDA
        info["estrelas"] = _estrelas(self.vidas) if self.vidas > 0 and self.onda >= 3 else 0
        info["inicio_tardio"] = self._tardia
        info["onda_inicial"] = 2 if self._tardia else 1
        return info


class ComTardiaVencida(ComTardia):
    """Como ComTardia, mas toda partida completa termina sem estrelas e toda tardia com 3 (para testar a janela)."""

    def _info(self) -> dict:
        info = super()._info()
        info["estrelas"] = 3 if self._tardia else 0
        return info
