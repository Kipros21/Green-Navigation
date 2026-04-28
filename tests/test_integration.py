"""
Tests de integración: combinaciones de funciones.
"""

import pytest
import numpy as np

from src.navigation import haversine_nm, bearing, relative_angle
from src.fuel import estimar_desplazamiento, estimar_consumo_horario, estimar_co2, costo_usd


class TestFlujoCompleto:
    """Tests que simulan el flujo real del optimizador."""

    def test_consumo_viaje_houston_miami(self, buque_carguero, coords_houston, coords_miami):
        """
        Simula un viaje Houston→Miami en línea recta a 11 nudos.
        Verifica que el consumo total sea razonable.
        """
        dist_nm = haversine_nm(*coords_houston, *coords_miami)
        sog = 11.0  # nudos
        tiempo_horas = dist_nm / sog

        desp = estimar_desplazamiento(
            buque_carguero["Length"],
            buque_carguero["Width"],
            buque_carguero["Draft"],
            buque_carguero["is_tanker"],
        )
        consumo_hora = estimar_consumo_horario(sog, desp)
        consumo_total = consumo_hora * tiempo_horas
        co2 = estimar_co2(consumo_total)
        costo = costo_usd(consumo_total)

        # Validaciones razonables
        assert dist_nm == pytest.approx(818, abs=10)
        assert tiempo_horas == pytest.approx(74, abs=2)  # ~3 días
        assert 30 < consumo_total < 80  # toneladas razonables
        assert co2 > consumo_total  # factor 3.114
        assert costo > 0

    def test_bearing_y_angulo_relativo_consistente(self):
        """
        Si un buque va al este (bearing ~90°) y el viento viene del norte (0°),
        el ángulo relativo debe ser 90° (viento de través).
        """
        heading = bearing(0, 0, 0, 1)  # este puro
        wind_dir = 0  # viento del norte
        rel = relative_angle(heading, wind_dir)
        assert rel == pytest.approx(90, abs=0.1)

    def test_tanquero_consume_mas_que_carguero(self, coords_houston, coords_miami):
        """
        Con mismas dimensiones, tanquero (Cb=0.75) debe consumir más
        que carguero (Cb=0.65) porque tiene mayor desplazamiento.
        """
        L, W, D = 200, 32, 10
        dist = haversine_nm(*coords_houston, *coords_miami)
        sog = 11.0
        tiempo = dist / sog

        carguero_desp = estimar_desplazamiento(L, W, D, is_tanker=0)
        tanquero_desp = estimar_desplazamiento(L, W, D, is_tanker=1)

        carguero_consumo = estimar_consumo_horario(sog, carguero_desp) * tiempo
        tanquero_consumo = estimar_consumo_horario(sog, tanquero_desp) * tiempo

        assert tanquero_consumo > carguero_consumo

    def test_velocidad_baja_ahorra_combustible(self, buque_carguero, coords_houston, coords_miami):
        """
        A menor velocidad, menor consumo total por viaje
        (aunque tome más tiempo). Clave del slow steaming.
        """
        dist = haversine_nm(*coords_houston, *coords_miami)
        desp = estimar_desplazamiento(
            buque_carguero["Length"],
            buque_carguero["Width"],
            buque_carguero["Draft"],
            buque_carguero["is_tanker"],
        )

        # Velocidad alta: 15 kn
        consumo_rapido = estimar_consumo_horario(15, desp) * (dist / 15)
        # Velocidad baja: 10 kn
        consumo_lento = estimar_consumo_horario(10, desp) * (dist / 10)

        assert consumo_lento < consumo_rapido

    def test_co2_siempre_mayor_que_combustible(self):
        """Factor IMO: CO2 = 3.114 × combustible, siempre."""
        for consumo in [1, 5, 10, 50, 100]:
            co2 = estimar_co2(consumo)
            assert co2 == pytest.approx(consumo * 3.114, rel=0.001)


class TestValoresExtremos:
    """Tests con valores en los límites para asegurar robustez."""

    def test_sog_muy_alto(self):
        """Velocidades altas no deben romper el cálculo."""
        c = estimar_consumo_horario(30, 50000)
        assert c > 0
        assert not np.isnan(c)
        assert not np.isinf(c)

    def test_distancia_corta(self):
        """1 grado de diferencia ≈ 60 nm."""
        d = haversine_nm(29.0, -95.0, 30.0, -95.0)
        assert d == pytest.approx(60, abs=1)

    def test_angulo_en_bordes(self):
        """Los bordes 0 y 360 deben funcionar igual."""
        assert relative_angle(0, 360) == pytest.approx(0, abs=0.001)
        assert relative_angle(360, 0) == pytest.approx(0, abs=0.001)
