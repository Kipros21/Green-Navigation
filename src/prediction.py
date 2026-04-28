"""
Predicción de velocidad (SOG) usando el modelo XGBoost.
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict

from src.navigation import relative_angle


def construir_features(heading, lat, lon, timestamp, ds_waves, ds_wind, ds_currents, buque):
    """
    Construye el vector de 25 features para el modelo XGBoost.
    
    Interpola datos climáticos de Copernicus en (lat, lon, time)
    y combina con características del buque.
    
    Esta lógica estaba duplicada dentro de `predecir_velocidad` en 4 archivos
    y también en `predecir_condiciones_arista` de route_optimization.py.
    """
    # --- Oleaje ---
    try:
        waves = ds_waves.interp(latitude=lat, longitude=lon, time=timestamp, method="linear")
        VHM0 = float(waves["VHM0"].values)
        VTM10 = float(waves["VTM10"].values)
        VMDR = float(waves["VMDR"].values)
    except Exception:
        VHM0, VTM10, VMDR = 1.0, 6.0, 180.0

    # --- Viento ---
    try:
        wind = ds_wind.interp(latitude=lat, longitude=lon, time=timestamp, method="linear")
        wind_u = float(wind["eastward_wind"].values)
        wind_v = float(wind["northward_wind"].values)
    except Exception:
        wind_u, wind_v = 0.0, 0.0

    # --- Corrientes ---
    try:
        curr = ds_currents.interp(latitude=lat, longitude=lon, time=timestamp, method="linear")
        current_u = float(curr["uo"].values)
        current_v = float(curr["vo"].values)
    except Exception:
        current_u, current_v = 0.0, 0.0

    # Magnitudes y direcciones
    wind_speed = np.sqrt(wind_u ** 2 + wind_v ** 2)
    current_speed = np.sqrt(current_u ** 2 + current_v ** 2)
    wind_dir = (np.degrees(np.arctan2(wind_u, wind_v)) + 180) % 360
    current_dir = (np.degrees(np.arctan2(current_u, current_v)) + 180) % 360

    # Ángulos relativos
    wave_rel = relative_angle(heading, VMDR)
    wind_rel = relative_angle(heading, wind_dir)
    curr_rel = relative_angle(heading, current_dir)

    # Ratio del buque
    beam_draft_ratio = buque["Width"] / buque["Draft"] if buque["Draft"] > 0 else 10.0

    return {
        "VHM0": VHM0,
        "VTM10": VTM10,
        "wave_rel_angle": wave_rel,
        "VHM0_x_wave_angle": VHM0 * np.cos(np.radians(wave_rel)),
        "VHM0_squared": VHM0 ** 2,
        "wind_speed": wind_speed,
        "wind_rel_angle": wind_rel,
        "wind_head_component": wind_speed * np.cos(np.radians(wind_rel)),
        "wind_x_angle": wind_speed * np.cos(np.radians(wind_rel)),
        "wind_squared": wind_speed ** 2,
        "wave_wind_combined": VHM0 * wind_speed,
        "beaufort": min(round(wind_speed / 1.5), 12),
        "current_speed": current_speed,
        "current_rel_angle": curr_rel,
        "current_head_component": current_speed * np.cos(np.radians(curr_rel)),
        "current_x_angle": current_speed * np.cos(np.radians(curr_rel)),
        "Length": buque["Length"],
        "Width": buque["Width"],
        "Draft": buque["Draft"],
        "length_width_ratio": buque["Length"] / buque["Width"],
        "beam_draft_ratio": beam_draft_ratio,
        "displacement_proxy": buque["Length"] * buque["Width"] * buque["Draft"],
        "is_tanker": buque["is_tanker"],
        "wave_sector": 0 if wave_rel <= 45 else (1 if wave_rel <= 135 else 2),
        "month": pd.Timestamp(timestamp).month,
    }


def predecir_velocidad(model, features_list, heading, lat, lon, timestamp,
                       ds_waves, ds_wind, ds_currents, buque):
    """
    Predice la velocidad (SOG) del buque en un punto dado.
    
    Returns:
        Tupla (sog_predicho, dict_condiciones_climaticas)
        SOG mínimo clampeado a 1.0 nudos.
    """
    features = construir_features(
        heading, lat, lon, timestamp, ds_waves, ds_wind, ds_currents, buque
    )

    X = pd.DataFrame([features])[features_list]
    sog = max(float(model.predict(X)[0]), 1.0)

    clima = {
        "VHM0": features["VHM0"],
        "wind_speed": features["wind_speed"],
        "current_speed": features["current_speed"],
        "wave_rel": features["wave_rel_angle"],
        "wind_rel": features["wind_rel_angle"],
    }

    return sog, clima


def predecir_velocidad_simple(model, features_list, heading, lat, lon, timestamp,
                              ds_waves, ds_wind, ds_currents, buque):
    """
    Versión que retorna solo el SOG (sin dict de clima).
    Usada en validation_vs_real.py donde no se necesitan las condiciones.
    """
    sog, _ = predecir_velocidad(
        model, features_list, heading, lat, lon, timestamp,
        ds_waves, ds_wind, ds_currents, buque
    )
    return sog
