"""
Parámetros globales del proyecto.
Extraídos de todos los scripts donde estaban hardcodeados.
"""

import os

# Centralizar rutas para una mejor consistencia y mantenimiento
DATA_DIR = "data"
COPERNICUS_DIR = os.path.join(DATA_DIR, "copernicus")
ROUTING_DIR = os.path.join(DATA_DIR, "routing")
MODEL_DIR = "models"

# Artefactos del modelo
MODEL_PATH = os.path.join(MODEL_DIR, "best_model_v2.pkl")
FEATURES_PATH = os.path.join(MODEL_DIR, "features_v2.csv")
SEA_MASK_PATH = os.path.join(MODEL_DIR, "sea_mask.pkl")

# Datos de buques
SHIPS_PATH = os.path.join(DATA_DIR, "ships_clean.parquet")
TRIP_STATS_PATH = os.path.join(DATA_DIR, "trip_stats_region.parquet")

# REGIÓN DE COBERTURA

# Bounding box: Golfo de México + Costa Este + Caribe
BOUNDING_BOX = {
    "lat_min": 8,
    "lat_max": 52,
    "lon_min": -100,
    "lon_max": -60,
}

# PIPELINE — Limpieza de datos

# Ships cleaning (01_ships_cleaning.py)
VESSEL_TYPES_VALIDOS = [70, 71, 72, 73, 74, 80, 81, 82, 83, 84]
MMSI_MIN = 200_000_000
MMSI_MAX = 799_999_999
LENGTH_MIN, LENGTH_MAX = 50, 400
WIDTH_MIN, WIDTH_MAX = 10, 65
DRAFT_MIN, DRAFT_MAX = 3, 25

# Logs cleaning (02_logs_cleaning.py)
LAT_MIN, LAT_MAX = -90, 90
LON_MIN, LON_MAX = -180, 180
SOG_MIN, SOG_MAX = 0, 30
COG_MIN, COG_MAX = 0, 360
HEADING_MIN, HEADING_MAX = 0, 360
HEADING_NO_DISPONIBLE = 511.0
STATUS_NAVEGACION = [0, 3, 4]
VELOCIDAD_MAX_IMPLICITA = 35  # nudos

# Trip segmentation (03_trip_segmentation.py)
GAP_HORAS = 6
MIN_DURACION_HORAS = 12
MIN_PINGS = 20

# Trip filtering (04_trip_filtering.py)
MIN_DURACION_FILTRO = 24  # horas
MIN_SOG_MEAN = 1
MIN_SOG_MAX = 1

# Validation (validation_vs_real.py)
RADIO_PUERTO = 1.5  # grados (~90 nm)
MAX_VIAJES_POR_PAR = 10

# MODELO ML

RANDOM_STATE = 42
TEST_SIZE = 0.2
MAX_SAMPLE_TRAINING = 8_000_000
SOG_MIN_TRAINING = 2  # Filtro SOG > 2 nudos para training

# Features del modelo v2 (25 features)
FEATURES_V2 = [
    "VHM0", "VTM10", "wave_rel_angle",
    "VHM0_x_wave_angle", "VHM0_squared",
    "wind_speed", "wind_rel_angle", "wind_head_component",
    "wind_x_angle", "wind_squared",
    "wave_wind_combined", "beaufort",
    "current_speed", "current_rel_angle",
    "current_head_component", "current_x_angle",
    "Length", "Width", "Draft",
    "length_width_ratio", "beam_draft_ratio", "displacement_proxy",
    "is_tanker",
    "wave_sector",
    "month",
]

# OPTIMIZACIÓN

GRAPH_RESOLUTION = 1.0  # grados
MAX_NODOS_ASTAR = 3000
DEFAULT_W_FUEL = 0.7
DEFAULT_W_TIME = 0.3
GRAPH_MARGIN = 3.0  # grados de margen

# COMBUSTIBLE Y EMISIONES

HFO_PRICE_USD_PER_TON = 600.0
CO2_FACTOR = 3.114
ADMIRALTY_COEFFICIENT = 500
SOG_REFERENCIA = 11.0  # nudos (promedio flota para comparación ortodrómica)

# BUQUE DE REFERENCIA (para sensibilidad y demos)
DEFAULT_SHIP = {
    "Length": 200.0,
    "Width": 32.0,
    "Draft": 10.0,
    "is_tanker": 0,
}
