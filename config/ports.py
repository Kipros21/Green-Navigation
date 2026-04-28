"""
Puertos de referencia con coordenadas.
"""

# Para el dashboard (con estado)
PUERTOS_DISPLAY = {
    "Houston, TX": (29.0, -95.0),
    "Miami, FL": (26.0, -80.0),
    "Nueva Orleans, LA": (30.0, -90.0),
    "Jacksonville, FL": (30.0, -81.0),
    "Norfolk, VA": (37.0, -76.0),
    "Nueva York, NY": (40.0, -74.0),
    "Corpus Christi, TX": (28.0, -97.0),
    "Tampa, FL": (28.0, -83.0),
}

# Para validación y API (nombres cortos)
PUERTOS = {
    "Houston": (29.0, -95.0),
    "Miami": (26.0, -80.0),
    "Nueva Orleans": (30.0, -90.0),
    "Jacksonville": (30.0, -81.0),
    "Norfolk": (37.0, -76.0),
    "Nueva York": (40.0, -74.0),
    "Corpus Christi": (28.0, -97.0),
    "Tampa": (28.0, -83.0),
}

# Pares de puertos para validación
PARES_ANALISIS = [
    ("Houston", "Miami"),
    ("Houston", "Tampa"),
    ("Houston", "Jacksonville"),
    ("Nueva Orleans", "Miami"),
    ("Norfolk", "Jacksonville"),
    ("Houston", "Nueva York"),
    ("Nueva Orleans", "Tampa"),
    ("Corpus Christi", "Houston"),
]
