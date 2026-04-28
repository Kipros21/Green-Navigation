"""
Tests para src/fuel.py
"""

import pytest

from src.fuel import (
    estimar_desplazamiento,
    estimar_consumo_horario,
    estimar_co2,
    costo_usd,
)


# estimar_desplazamiento
class TestEstimarDesplazamiento:
    def test_carguero_tipico(self, buque_carguero):
        """Carguero 200x32x10 con Cb=0.65 → ~42,640 ton."""
        d = estimar_desplazamiento(
            buque_carguero["Length"], buque_carguero["Width"],
            buque_carguero["Draft"], buque_carguero["is_tanker"]
        )
        # Cb * L * W * D * ρ = 0.65 * 200 * 32 * 10 * 1.025
        assert d == pytest.approx(42640, abs=1)

    def test_tanquero_mas_pesado_que_carguero(self):
        """Tanquero (Cb=0.75) debe pesar más que carguero (Cb=0.65) a igual tamaño."""
        carguero = estimar_desplazamiento(200, 32, 10, is_tanker=0)
        tanquero = estimar_desplazamiento(200, 32, 10, is_tanker=1)
        assert tanquero > carguero

    def test_desplazamiento_positivo(self):
        d = estimar_desplazamiento(200, 32, 10, is_tanker=0)
        assert d > 0

    def test_escala_con_dimensiones(self):
        """Si duplico length, desplazamiento se duplica."""
        d1 = estimar_desplazamiento(200, 32, 10, is_tanker=0)
        d2 = estimar_desplazamiento(400, 32, 10, is_tanker=0)
        assert d2 == pytest.approx(d1 * 2, rel=0.001)


# estimar_consumo_horario
class TestEstimarConsumoHorario:
    def test_sog_cero_consumo_cero(self):
        assert estimar_consumo_horario(0, 50000) == 0.0

    def test_sog_negativo_consumo_cero(self):
        """SOG negativo no tiene sentido físico — debe retornar 0."""
        assert estimar_consumo_horario(-5, 50000) == 0.0

    def test_consumo_crece_con_velocidad_al_cubo(self):
        """Al duplicar velocidad, consumo debe × 8 (V³)."""
        c1 = estimar_consumo_horario(10, 50000)
        c2 = estimar_consumo_horario(20, 50000)
        assert c2 == pytest.approx(c1 * 8, rel=0.001)

    def test_consumo_crece_con_desplazamiento(self):
        """Más desplazamiento → más consumo."""
        c_pequeno = estimar_consumo_horario(12, 20000)
        c_grande = estimar_consumo_horario(12, 80000)
        assert c_grande > c_pequeno

    def test_consumo_positivo(self):
        c = estimar_consumo_horario(12, 50000)
        assert c > 0

    def test_carguero_tipico_consumo_razonable(self, buque_carguero):
        """Un carguero a 12 kn debería consumir entre 0.3 y 3 ton/h."""
        d = estimar_desplazamiento(
            buque_carguero["Length"], buque_carguero["Width"],
            buque_carguero["Draft"], buque_carguero["is_tanker"]
        )
        c = estimar_consumo_horario(12, d)
        assert 0.3 < c < 3.0


# estimar_co2
class TestEstimarCO2:
    def test_factor_imo(self):
        """3.114 ton CO2 por ton HFO (IMO)."""
        assert estimar_co2(1.0) == pytest.approx(3.114, abs=0.001)

    def test_escala_lineal(self):
        assert estimar_co2(10) == pytest.approx(31.14, abs=0.01)

    def test_cero_consumo_cero_co2(self):
        assert estimar_co2(0) == 0

    def test_co2_mayor_que_consumo(self):
        """El CO2 siempre es mayor que el combustible (factor 3.114)."""
        for consumo in [1, 10, 100, 1000]:
            assert estimar_co2(consumo) > consumo

# costo_usd
class TestCostoUsd:
    def test_precio_default(self):
        """$600/ton × 1 ton = $600"""
        assert costo_usd(1.0) == 600.0

    def test_precio_custom(self):
        assert costo_usd(1.0, precio_por_ton=500) == 500

    def test_escala_lineal(self):
        assert costo_usd(10) == 6000
