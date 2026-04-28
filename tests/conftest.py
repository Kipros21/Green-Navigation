"""
Fixtures comunes para los tests.
"""

import pytest


@pytest.fixture
def buque_carguero():
    """Buque carguero típico de referencia."""
    return {
        "Length": 200.0,
        "Width": 32.0,
        "Draft": 10.0,
        "is_tanker": 0,
    }


@pytest.fixture
def buque_tanquero():
    """Buque tanquero típico."""
    return {
        "Length": 250.0,
        "Width": 40.0,
        "Draft": 12.0,
        "is_tanker": 1,
    }


@pytest.fixture
def coords_houston():
    return (29.0, -95.0)


@pytest.fixture
def coords_miami():
    return (26.0, -80.0)


@pytest.fixture
def coords_nueva_orleans():
    return (30.0, -90.0)
