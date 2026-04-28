"""
Estimación de combustible, desplazamiento y emisiones.

Basado en la fórmula de Admiralty para potencia propulsiva.

Fórmula del Almirantazgo:
    P = (Δ^(2/3) × V³) / C_admiralty
    FC (ton/h) = SFC × P
    
Con valores típicos:
    C_adm ≈ 400-600 para cargueros/tanqueros modernos
    SFC ≈ 0.000185 ton/kWh (motor diésel lento)
"""

import numpy as np


def estimar_desplazamiento(length, width, draft, is_tanker):
    """
    Estima el desplazamiento del buque en toneladas.
    
    Cb = coeficiente de bloque:
        0.65 para cargueros (formas más finas)
        0.75 para tanqueros (formas más llenas)
    
    Args:
        length: Eslora en metros
        width: Manga en metros
        draft: Calado en metros
        is_tanker: 1 si tanquero, 0 si carguero (o bool)
    """
    cb = 0.75 if is_tanker else 0.65
    return cb * length * width * draft * 1.025  # 1.025 = densidad agua de mar


def estimar_consumo_horario(sog, displacement, c_admiralty=500):
    """
    Estima consumo de combustible en ton/hora usando fórmula de Admiralty.
    
    NOTA: Esta es una aproximación. El consumo real depende de factores
    no observables (RPM, estado del motor, suciedad del casco, carga).
    El error se amplifica al cubo con la velocidad.
    
    Args:
        sog: Speed Over Ground en nudos
        displacement: Desplazamiento en toneladas
        c_admiralty: Coeficiente de Admiralty (default 500)
    """
    if sog <= 0:
        return 0.0
    power = (displacement ** (2 / 3)) * (sog ** 3) / c_admiralty
    return 0.000185 * power


def estimar_co2(consumo_combustible):
    """
    Emisiones de CO2 en toneladas.
    Factor: 3.114 ton CO2 / ton HFO (IMO Fourth GHG Study 2020).
    """
    return consumo_combustible * 3.114


def costo_usd(consumo_ton, precio_por_ton=600.0):
    """Costo en USD del combustible consumido."""
    return consumo_ton * precio_por_ton
