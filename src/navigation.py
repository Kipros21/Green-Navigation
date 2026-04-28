"""
Funciones de navegación marítima.
"""

import numpy as np


def haversine_nm(lat1, lon1, lat2, lon2):
    """
    Distancia en millas náuticas entre dos puntos usando Haversine.
    
    Usada en: A*, validación de saltos espaciales, comparación ortodrómica,
    cálculo de distancias entre pings, heurística A*.
    """
    R = 3440.065  # Radio de la Tierra en millas náuticas
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return R * 2 * np.arcsin(np.sqrt(a))


def bearing(lat1, lon1, lat2, lon2):
    """
    Rumbo inicial (bearing) entre dos puntos en grados [0, 360).
    
    Usada en: cálculo de heading entre nodos del grafo A*,
    para derivar ángulos relativos buque-clima.
    """
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlon = lon2 - lon1
    x = np.sin(dlon) * np.cos(lat2)
    y = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dlon)
    return (np.degrees(np.arctan2(x, y)) + 360) % 360


def relative_angle(heading, direction):
    """
    Ángulo relativo entre el rumbo del buque y una dirección climática.
    
    0° = de proa (head-on), 180° = de popa (following).
    Rango: [0, 180]
    
    Usada en: predecir_velocidad, feature_engineering, construir_features.
    Equivalente al lambda `ra` que estaba inline en sensitivity_analysis.py y validation_vs_real.py.
    """
    diff = abs(heading - direction)
    return diff if diff <= 180 else 360 - diff


def componentes_a_direccion(u, v):
    """
    Convierte componentes U/V a dirección meteorológica ("de dónde viene").
    U = componente este, V = componente norte.
    Resultado en grados [0, 360].
    
    Usada en: feature_engineering.py → calcular dirección de viento y corrientes.
    """
    dir_hacia = (np.degrees(np.arctan2(u, v)) + 360) % 360
    dir_desde = (dir_hacia + 180) % 360
    return dir_desde


def calcular_magnitud(u, v):
    """Magnitud a partir de componentes U/V."""
    return np.sqrt(u ** 2 + v ** 2)


def puerto_mas_cercano(lat, lon, puertos):
    """
    Retorna el nombre del puerto más cercano y la distancia en nm.
    
    Args:
        lat, lon: Coordenadas del punto
        puertos: Dict {nombre: (lat, lon)}
    
    Usada en: validation_vs_real.py para asociar viajes a pares de puertos.
    """
    mejor = None
    mejor_dist = float("inf")
    for nombre, (plat, plon) in puertos.items():
        d = haversine_nm(lat, lon, plat, plon)
        if d < mejor_dist:
            mejor_dist = d
            mejor = nombre
    return mejor, mejor_dist
