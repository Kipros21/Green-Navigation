"""
AI Weather Routing — FastAPI Service v2
Con Redis cache + métricas Prometheus.
"""

import os
import pickle
import time

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from prometheus_fastapi_instrumentator import Instrumentator
from prometheus_client import Counter, Histogram, Gauge

from src.navigation import haversine_nm
from src.fuel import estimar_desplazamiento, estimar_consumo_horario, estimar_co2, costo_usd
from src.optimizer import optimizar_ruta
from src.climate import cargar_clima_mes
from config.params import (
    MODEL_PATH, FEATURES_PATH, SEA_MASK_PATH,
    GRAPH_RESOLUTION, MAX_NODOS_ASTAR, DEFAULT_W_FUEL, DEFAULT_W_TIME,
    SOG_REFERENCIA, GRAPH_MARGIN,
)
from api.cache import RouteCache

# =============================================================================
# APP
# =============================================================================
app = FastAPI(
    title="AI Weather Routing API",
    description="Optimización de rutas marítimas mediante Machine Learning",
    version="2.0.0",
)

# Instrumentación Prometheus (auto-expone /metrics)
Instrumentator().instrument(app).expose(app, endpoint="/api/v1/metrics")

# Métricas custom
ROUTES_OPTIMIZED = Counter(
    "routes_optimized_total",
    "Total de rutas optimizadas",
    ["status", "cache_hit"],
)
OPTIMIZATION_DURATION = Histogram(
    "optimization_duration_seconds",
    "Tiempo de optimización en segundos",
    buckets=[5, 10, 30, 60, 120, 300, 600],
)
FUEL_SAVINGS_PCT = Histogram(
    "fuel_savings_percent",
    "Porcentaje de ahorro de combustible vs ortodrómica",
    buckets=[0, 10, 20, 30, 40, 50, 60, 70],
)
CLIMATE_CACHE_SIZE = Gauge(
    "climate_months_cached",
    "Meses de clima cargados en memoria",
)

# CARGA DE ARTEFACTOS

print("Cargando modelo...")
model = joblib.load(MODEL_PATH)
features_list = pd.read_csv(FEATURES_PATH, header=None)[0].tolist()
print(f"Modelo cargado: {len(features_list)} features")

sea_mask = None
if os.path.exists(SEA_MASK_PATH):
    with open(SEA_MASK_PATH, "rb") as f:
        sea_mask = pickle.load(f)
    n_mar = sum(1 for v in sea_mask.values() if v)
    print(f"Máscara de tierra: {n_mar} nodos de mar")

# Cache de rutas en Redis
route_cache = RouteCache()

# Cache de clima por mes (en memoria)
_climate_cache = {}


def _get_climate(month):
    if month not in _climate_cache:
        print(f"Cargando clima mes {month}...")
        _climate_cache[month] = cargar_clima_mes(month)
        CLIMATE_CACHE_SIZE.set(len(_climate_cache))
    return _climate_cache[month]


# SCHEMAS

class OptimizeRequest(BaseModel):
    origin_lat: float = Field(..., ge=-90, le=90)
    origin_lon: float = Field(..., ge=-180, le=180)
    dest_lat: float = Field(..., ge=-90, le=90)
    dest_lon: float = Field(..., ge=-180, le=180)
    ship_length: float = Field(200, ge=50, le=400)
    ship_width: float = Field(32, ge=10, le=65)
    ship_draft: float = Field(10, ge=3, le=25)
    is_tanker: bool = Field(False)
    month: int = Field(..., ge=1, le=12)
    day: int = Field(15, ge=1, le=28)
    weight_fuel: float = Field(DEFAULT_W_FUEL, ge=0, le=1)
    weight_time: float = Field(DEFAULT_W_TIME, ge=0, le=1)


class OptimizeResponse(BaseModel):
    status: str
    route: dict = None
    comparison: dict = None
    metadata: dict = None
    error: str = None



# ENDPOINTS

@app.get("/api/v1/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "features_count": len(features_list),
        "sea_mask_loaded": sea_mask is not None,
        "climate_months_cached": list(_climate_cache.keys()),
        "cache": route_cache.stats(),
    }


@app.get("/api/v1/ports")
def list_ports():
    from config.ports import PUERTOS
    return {name: {"lat": c[0], "lon": c[1]} for name, c in PUERTOS.items()}


@app.post("/api/v1/optimize", response_model=OptimizeResponse)
def optimize(req: OptimizeRequest):
    start_time = time.time()
    req_dict = req.model_dump()

    # Intentar cache primero
    cached = route_cache.get(req_dict)
    if cached:
        ROUTES_OPTIMIZED.labels(status="success", cache_hit="true").inc()
        cached["metadata"]["from_cache"] = True
        return OptimizeResponse(**cached)

    buque = {
        "Length": req.ship_length,
        "Width": req.ship_width,
        "Draft": req.ship_draft,
        "is_tanker": 1 if req.is_tanker else 0,
    }

    try:
        ds_waves, ds_wind, ds_currents = _get_climate(req.month)
    except Exception as e:
        ROUTES_OPTIMIZED.labels(status="error", cache_hit="false").inc()
        raise HTTPException(status_code=500, detail=f"Error cargando clima: {e}")

    timestamp = f"2024-{req.month:02d}-{req.day:02d}T00:00:00"
    origen = (req.origin_lat, req.origin_lon)
    destino = (req.dest_lat, req.dest_lon)

    try:
        resultado = optimizar_ruta(
            model=model, features_list=features_list,
            origen=origen, destino=destino,
            buque=buque, timestamp=timestamp,
            ds_waves=ds_waves, ds_wind=ds_wind, ds_currents=ds_currents,
            sea_mask=sea_mask, resolucion=GRAPH_RESOLUTION,
            w_fuel=req.weight_fuel, w_time=req.weight_time,
            max_nodos=MAX_NODOS_ASTAR, margen=GRAPH_MARGIN,
        )
    except Exception as e:
        ROUTES_OPTIMIZED.labels(status="error", cache_hit="false").inc()
        return OptimizeResponse(status="error", error=str(e))

    if resultado is None:
        ROUTES_OPTIMIZED.labels(status="error", cache_hit="false").inc()
        return OptimizeResponse(status="error", error="No se encontró ruta viable")

    # Comparación ortodrómica
    dist_orto = haversine_nm(origen[0], origen[1], destino[0], destino[1])
    displacement = estimar_desplazamiento(
        buque["Length"], buque["Width"], buque["Draft"], buque["is_tanker"]
    )
    tiempo_orto = dist_orto / SOG_REFERENCIA
    fuel_orto = estimar_consumo_horario(SOG_REFERENCIA, displacement) * tiempo_orto
    ahorro_pct = (1 - resultado["total_fuel_ton"] / fuel_orto) * 100

    elapsed = time.time() - start_time

    # Observar métricas
    OPTIMIZATION_DURATION.observe(elapsed)
    FUEL_SAVINGS_PCT.observe(max(0, ahorro_pct))
    ROUTES_OPTIMIZED.labels(status="success", cache_hit="false").inc()

    response = {
        "status": "success",
        "route": {
            "waypoints": [{"lat": p[0], "lon": p[1]} for p in resultado["path"]],
            "total_distance_nm": round(resultado["total_distance_nm"], 1),
            "total_fuel_ton": round(resultado["total_fuel_ton"], 2),
            "total_co2_ton": round(resultado["total_co2_ton"], 2),
            "total_time_hours": round(resultado["total_time_hours"], 1),
            "avg_sog_kn": round(resultado["avg_sog"], 1),
            "cost_usd": round(costo_usd(resultado["total_fuel_ton"]), 0),
        },
        "comparison": {
            "orthodromic_distance_nm": round(dist_orto, 1),
            "orthodromic_fuel_ton": round(fuel_orto, 2),
            "fuel_savings_pct": round(ahorro_pct, 1),
        },
        "metadata": {
            "computation_time_s": round(elapsed, 1),
            "nodes_explored": resultado.get("nodos_explorados", 0),
            "nodes_navigable": resultado.get("nodos_navegables", 0),
            "nodes_land_filtered": resultado.get("nodos_filtrados", 0),
            "graph_resolution_deg": GRAPH_RESOLUTION,
            "from_cache": False,
        },
    }

    # Guardar en cache
    route_cache.set(req_dict, response)

    return OptimizeResponse(**response)


@app.post("/api/v1/reload-climate")
def reload_climate():
    """Notificación del climate-updater para recargar datos."""
    _climate_cache.clear()
    CLIMATE_CACHE_SIZE.set(0)
    return {"status": "climate cache cleared"}


@app.post("/api/v1/cache/clear")
def clear_cache():
    """Borra todas las rutas cacheadas en Redis."""
    count = route_cache.clear()
    return {"status": "ok", "keys_removed": count}


@app.get("/api/v1/cache/stats")
def cache_stats():
    """Estadísticas del cache de rutas."""
    return route_cache.stats()
