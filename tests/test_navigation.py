"""
Tests para src/navigation.py
"""

import pytest
import numpy as np

from src.navigation import (
    haversine_nm,
    bearing,
    relative_angle,
    componentes_a_direccion,
    calcular_magnitud,
    puerto_mas_cercano,
)


# haversine_nm
class TestHaversineNM:
    def test_mismo_punto_es_cero(self):
        assert haversine_nm(29.0, -95.0, 29.0, -95.0) == pytest.approx(0, abs=0.001)

    def test_houston_miami(self, coords_houston, coords_miami):
        """Distancia Houston → Miami debería ser ~818 nm."""
        dist = haversine_nm(*coords_houston, *coords_miami)
        assert dist == pytest.approx(818, abs=5)

    def test_distancia_simetrica(self):
        """haversine(A,B) == haversine(B,A)"""
        d1 = haversine_nm(29.0, -95.0, 26.0, -80.0)
        d2 = haversine_nm(26.0, -80.0, 29.0, -95.0)
        assert d1 == pytest.approx(d2, abs=0.001)

    def test_polo_a_polo(self):
        """Distancia polo norte a polo sur: ~π × R = ~10800 nm."""
        dist = haversine_nm(90, 0, -90, 0)
        # π × 3440.065 nm ≈ 10807 nm
        assert dist == pytest.approx(10807, abs=1)

    def test_distancia_positiva(self):
        dist = haversine_nm(29.0, -95.0, 26.0, -80.0)
        assert dist > 0


# bearing
class TestBearing:
    def test_norte_puro(self):
        """De (0,0) a (1,0) debería ser ~0° (norte)."""
        b = bearing(0, 0, 1, 0)
        assert b == pytest.approx(0, abs=0.1)

    def test_este_puro(self):
        """De (0,0) a (0,1) debería ser ~90° (este)."""
        b = bearing(0, 0, 0, 1)
        assert b == pytest.approx(90, abs=0.1)

    def test_sur_puro(self):
        """De (1,0) a (0,0) debería ser ~180° (sur)."""
        b = bearing(1, 0, 0, 0)
        assert b == pytest.approx(180, abs=0.1)

    def test_oeste_puro(self):
        """De (0,0) a (0,-1) debería ser ~270° (oeste)."""
        b = bearing(0, 0, 0, -1)
        assert b == pytest.approx(270, abs=0.1)

    def test_rango_valido(self):
        """El bearing siempre está en [0, 360)."""
        b = bearing(29.0, -95.0, 26.0, -80.0)
        assert 0 <= b < 360

# relative_angle
class TestRelativeAngle:
    def test_mismo_angulo(self):
        assert relative_angle(0, 0) == 0
        assert relative_angle(90, 90) == 0
        assert relative_angle(180, 180) == 0

    def test_opuesto(self):
        assert relative_angle(0, 180) == 180
        assert relative_angle(90, 270) == 180

    def test_diferencia_pequena(self):
        assert relative_angle(0, 45) == 45
        assert relative_angle(45, 0) == 45

    def test_cruce_360(self):
        """Debe manejar correctamente el cruce del 0/360."""
        # heading 10, direction 350 → diferencia real es 20°, no 340°
        assert relative_angle(10, 350) == 20
        assert relative_angle(350, 10) == 20

    def test_siempre_en_rango_0_180(self):
        """El ángulo relativo siempre está en [0, 180]."""
        for h in [0, 45, 90, 135, 180, 225, 270, 315]:
            for d in [0, 45, 90, 135, 180, 225, 270, 315]:
                r = relative_angle(h, d)
                assert 0 <= r <= 180

# componentes_a_direccion
class TestComponentesADireccion:
    def test_viento_desde_norte(self):
        """V positivo (viento que VA al norte) → viene del sur (180°)."""
        d = componentes_a_direccion(0, 5)
        assert d == pytest.approx(180, abs=0.1)

    def test_viento_desde_sur(self):
        """V negativo (viento que VA al sur) → viene del norte (0° o 360°)."""
        d = componentes_a_direccion(0, -5)
        assert d == pytest.approx(0, abs=0.1) or d == pytest.approx(360, abs=0.1)

    def test_rango_valido(self):
        d = componentes_a_direccion(3, -4)
        assert 0 <= d < 360

# calcular_magnitud
class TestCalcularMagnitud:
    def test_3_4_5(self):
        """Triángulo 3-4-5."""
        assert calcular_magnitud(3, 4) == 5.0

    def test_ceros(self):
        assert calcular_magnitud(0, 0) == 0.0

    def test_siempre_positiva(self):
        assert calcular_magnitud(-3, -4) == 5.0

# puerto_mas_cercano
class TestPuertoMasCercano:
    def test_puerto_exacto(self):
        puertos = {
            "Houston": (29.0, -95.0),
            "Miami": (26.0, -80.0),
        }
        nombre, dist = puerto_mas_cercano(29.0, -95.0, puertos)
        assert nombre == "Houston"
        assert dist == pytest.approx(0, abs=0.001)

    def test_puerto_cercano(self):
        puertos = {
            "Houston": (29.0, -95.0),
            "Miami": (26.0, -80.0),
        }
        # Punto más cerca de Miami
        nombre, _ = puerto_mas_cercano(26.5, -80.5, puertos)
        assert nombre == "Miami"
