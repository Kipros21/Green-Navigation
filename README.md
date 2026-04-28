# 🚢 AI Weather Routing

**Navegación Verde: Optimización de Rutas Marítimas mediante Machine Learning**

Sistema end-to-end que optimiza rutas de buques cargueros y tanqueros integrando datos AIS históricos, condiciones meteo-oceánicas de Copernicus Marine Service y un modelo XGBoost que actúa como Digital Twin del buque. El optimizador usa A* sobre un grafo del océano para encontrar la ruta de menor costo operativo (combustible + tiempo).

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-1.7-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-0.109-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.31-FF4B4B?logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Resultados Principales

| Métrica | Valor |
|---|---|
| Buques analizados | 11,936 (cargueros y tanqueros) |
| Viajes segmentados | 49,013 (Golfo de México + Costa Este) |
| Pings AIS procesados | 90.1 millones |
| Datos climáticos | 11.5 GB (Copernicus 2024) |
| Precisión del modelo (R²) | 0.678 |
| RMSE del modelo | 2.01 nudos |
| Ahorro conservador | ~30% combustible (rutas comparables) |
| Variación estacional | 36% entre mejor y peor mes |
| Viajes validados | 24 viajes, 100% con ahorro |

---

## Quick Start

### Con Docker (recomendado)

```bash
# 1. Clonar el repositorio
git clone https://github.com/tu-usuario/ai-weather-routing.git
cd ai-weather-routing

# 2. Configurar credenciales
cp .env.example .env
# Edita .env con tus credenciales de Copernicus

# 3. Colocar artefactos del modelo y datos
#    (ver sección "Requerimientos previos")

# 4. Levantar el stack
docker compose up -d

# 5. Acceder a los servicios
# Dashboard:    http://localhost:8080
# API docs:     http://localhost:8080/api/v1/health
# Grafana:      http://localhost:3000 (requiere --profile monitoring)
# Prometheus:   http://localhost:9090 (requiere --profile monitoring)
```

### Desarrollo local (sin Docker)

```bash
# Crear venv y activarlo
python -m venv .venv
source .venv/bin/activate   # Linux/Mac
# .venv\Scripts\activate    # Windows

# Instalar dependencias + el paquete src/ en modo editable
pip install -r requirements.txt
pip install -e .

# Ejecutar dashboard
streamlit run dashboard/app.py

# O ejecutar la API
uvicorn api.main:app --host 0.0.0.0 --port 8001 --reload
```

---

## Arquitectura del Sistema

```
                                    ┌──────────────────┐
                                    │      USUARIO     │
                                    └────────┬─────────┘
                                             │
                                    ┌────────▼─────────┐
                                    │  NGINX (8080)    │
                                    └────┬────────┬────┘
                                         │        │
                              ┌──────────┘        └──────────┐
                              │                              │
                    ┌─────────▼──────────┐       ┌───────────▼───────────┐
                    │    DASHBOARD       │       │    OPTIMIZER API      │
                    │   (Streamlit)      │       │     (FastAPI)         │
                    │   6 páginas        │       │   A* + XGBoost        │
                    └─────────┬──────────┘       └─────┬─────────┬───────┘
                              │                        │         │
                              └────────────┬───────────┘         │
                                           │                     │
                                ┌──────────▼──────────┐   ┌──────▼───────┐
                                │  src/ (core libs)   │   │    REDIS     │
                                │  - navigation.py    │   │   (Cache)    │
                                │  - fuel.py          │   └──────────────┘
                                │  - prediction.py    │
                                │  - climate.py       │
                                │  - optimizer.py     │
                                └──────────┬──────────┘
                                           │
              ┌────────────────────────────┼────────────────────────────┐
              │                            │                            │
   ┌──────────▼──────────┐      ┌──────────▼──────────┐      ┌──────────▼─────────┐
   │    models/          │      │    data/            │      │    config/         │
   │  - XGBoost v2       │      │  - copernicus/*.nc  │      │  - ports.py        │
   │  - sea_mask.pkl     │      │  - forecasts/       │      │  - params.py       │
   │  - features_v2.csv  │      │  - ships_clean      │      │                    │
   └─────────────────────┘      └──────────▲──────────┘      └────────────────────┘
                                           │
                                ┌──────────┴──────────┐
                                │  CLIMATE UPDATER    │
                                │  (cron cada 6h)     │
                                │  Copernicus API     │
                                └─────────────────────┘
```

---

## Estructura del Proyecto

```
ai-weather-routing/
│
├── src/                            # Paquete core (funciones compartidas)
│   ├── navigation.py               # haversine, bearing, relative_angle
│   ├── fuel.py                     # Admiralty, CO2, displacement
│   ├── prediction.py               # XGBoost inference + features
│   ├── climate.py                  # Carga de NetCDF Copernicus
│   └── optimizer.py                # A* unificado
│
├── config/                         # Configuración centralizada
│   ├── ports.py                    # Coordenadas de puertos
│   └── params.py                   # Parámetros del sistema
│
├── api/                            # FastAPI service
│   ├── main.py                     # Endpoints REST
│   └── cache.py                    # Cliente Redis
│
├── dashboard/                      # Streamlit UI
│   └── app.py                      # 6 páginas interactivas
│
├── pipeline/                       # Scripts del pipeline de datos
│   ├── 01_ships_cleaning.py        # 540K → 11,936 buques
│   ├── 02_logs_cleaning.py         # 3.1B → 198M pings
│   ├── 03_trip_segmentation.py    # Gap 6h → viajes
│   ├── 04_trip_filtering.py        # Filtros de calidad
│   ├── 05_region_filtering.py      # Bounding box regional
│   ├── 06_copernicus_download.py   # Descarga clima
│   ├── 07_space_time_matching.py   # Interpolación AIS ↔ clima
│   └── 08_feature_engineering.py   # 25 features del modelo
│
├── modeling/                       # Entrenamiento
│   ├── model_training.py           # Baseline
│   └── model_improved.py           # Modelo v2 (R²=0.678)
│
├── optimization/                   # Motor standalone
│   ├── route_optimization.py
│   └── land_filter.py              # Máscara tierra/mar
│
├── validation/                     # Validación
│   ├── validation_vs_real.py
│   └── sensitivity_analysis.py
│
├── tests/                          # Tests con pytest
│   ├── test_navigation.py          # 23 tests
│   ├── test_fuel.py                # 17 tests
│   └── test_integration.py         # 8 tests
│
├── deploy/                         # Docker
│   ├── optimizer/Dockerfile
│   ├── dashboard/Dockerfile
│   ├── climate-updater/
│   ├── nginx/default.conf
│   └── monitoring/
│
├── models/                         # Artefactos (gitignored)
├── data/                           # Datos (gitignored)
├── docs/                           # Documentación
│
├── docker-compose.yml
├── pyproject.toml                  # Paquete instalable
├── requirements.txt
├── .env.example
└── README.md
```

---

## Requerimientos Previos

### Software

- Docker Desktop 20+ (para despliegue)
- Python 3.11+ (para desarrollo local)
- 8 GB RAM mínimo (16 GB recomendado)
- 50 GB de disco libre

### Credenciales

- Cuenta gratuita en [Copernicus Marine Service](https://marine.copernicus.eu/) para el Climate Updater

### Artefactos del modelo

El repositorio **no incluye los artefactos entrenados** por tamaño. Necesitas:

1. **Ejecutar el pipeline completo** (ver siguiente sección) para generarlos, o
2. **Contactar al autor** para obtener el modelo pre-entrenado

Archivos requeridos en `models/`:
```
models/
├── best_model_v2.pkl       # ~50 MB — XGBoost entrenado
├── features_v2.csv         # <1 KB — orden de features
└── sea_mask.pkl            # ~2 MB — máscara tierra/mar
```

---

## Pipeline de Datos

Para regenerar el modelo desde cero, ejecuta los 8 scripts en orden:

```bash
# Fase 1: Descargar datos AIS de NOAA (manual)
# https://marinecadastre.gov/ais/ → 12 meses de 2024

# Fase 2: Procesamiento
python pipeline/01_ships_cleaning.py         # ~5 min
python pipeline/02_logs_cleaning.py          # ~30 min (3.1B pings)
python pipeline/03_trip_segmentation.py      # ~10 min
python pipeline/04_trip_filtering.py         # ~2 min
python pipeline/05_region_filtering.py       # ~5 min

# Fase 3: Datos climáticos
python pipeline/06_copernicus_download.py    # ~1 hora
python pipeline/07_space_time_matching.py    # ~20 min
python pipeline/08_feature_engineering.py    # ~15 min

# Fase 4: Entrenamiento y optimización
python modeling/model_improved.py            # ~45 min
python optimization/land_filter.py           # ~5 min

# Fase 5: Validación (opcional)
python validation/validation_vs_real.py      # ~2 horas
python validation/sensitivity_analysis.py    # ~3 horas
```

Para una explicación detallada de cada fase, ver [docs/DOCUMENTATION.md](docs/DOCUMENTATION.md).

---

## Stack Tecnológico

| Capa | Tecnología |
|---|---|
| Lenguaje | Python 3.11 |
| Procesamiento geoespacial | GeoPandas, xarray, NetCDF4 |
| Procesamiento tabular | Pandas, NumPy, PyArrow |
| Modelado ML | XGBoost, LightGBM, scikit-learn |
| Optimización | NetworkX, heapq (A*) |
| API | FastAPI, Pydantic, Uvicorn |
| Dashboard | Streamlit, Plotly, Folium |
| Cache | Redis 7 |
| Datos climáticos | copernicusmarine CLI |
| Containerización | Docker, Docker Compose |
| Reverse proxy | Nginx |
| Monitoreo | Prometheus, Grafana |
| Tests | pytest |

---

## Despliegue con Docker

### Comandos básicos

```bash
# Levantar servicios core (optimizer, dashboard, nginx, redis)
docker compose up -d

# Agregar monitoreo (Prometheus + Grafana)
docker compose --profile monitoring up -d

# Agregar Climate Updater (requiere credenciales Copernicus)
docker compose --profile climate up -d

# Todo junto
docker compose --profile monitoring --profile climate up -d

# Ver estado
docker compose ps

# Ver logs en tiempo real
docker compose logs -f optimizer
docker compose logs -f dashboard

# Parar
docker compose down

# Parar + borrar volúmenes (nuclear)
docker compose down -v
```

### Profiles disponibles

- **(default)** → optimizer, dashboard, nginx, redis
- **monitoring** → agrega prometheus + grafana
- **climate** → agrega climate-updater (descarga forecast cada 6h)

### Puertos expuestos

| Servicio | Puerto | URL |
|---|---|---|
| Dashboard + API | 8080 | http://localhost:8080 |
| Grafana | 3000 | http://localhost:3000 (admin/admin) |
| Prometheus | 9090 | http://localhost:9090 |

---

## API REST

### Endpoints principales

| Método | Endpoint | Descripción |
|---|---|---|
| `GET`  | `/api/v1/health` | Health check |
| `GET`  | `/api/v1/ports` | Lista de puertos |
| `POST` | `/api/v1/optimize` | Optimizar ruta |
| `POST` | `/api/v1/reload-climate` | Recarga clima |
| `GET`  | `/api/v1/cache/stats` | Estadísticas de cache |
| `POST` | `/api/v1/cache/clear` | Limpiar cache |
| `GET`  | `/api/v1/metrics` | Métricas Prometheus |

### Ejemplo: Optimizar ruta

```bash
curl -X POST http://localhost:8080/api/v1/optimize \
  -H "Content-Type: application/json" \
  -d '{
    "origin_lat": 29.0, "origin_lon": -95.0,
    "dest_lat": 26.0, "dest_lon": -80.0,
    "ship_length": 200, "ship_width": 32, "ship_draft": 10,
    "is_tanker": false,
    "month": 6, "day": 15,
    "weight_fuel": 0.7, "weight_time": 0.3
  }'
```

Documentación interactiva disponible en: **http://localhost:8080/api/v1/docs**

---

## Tests

```bash
pip install pytest
pytest tests/ -v

# Con coverage
pip install pytest-cov
pytest tests/ --cov=src --cov-report=html
```

48 tests:
- `test_navigation.py` — 23 tests (haversine, bearing, ángulos)
- `test_fuel.py` — 17 tests (Admiralty, CO2, desplazamiento)
- `test_integration.py` — 8 tests (flujos combinados)

---

## Dashboard

Dashboard interactivo con 6 páginas:

| Página | Funcionalidad |
|---|---|
| 🗺️ Optimización de Ruta | Configurar O/D/buque, ejecutar A* |
| ✅ Validación Real | Resultados vs 24 viajes AIS |
| 📈 Sensibilidad | Estacionalidad + Pareto fuel/tiempo |
| 📊 Análisis de Flota | Estadísticas de 49,013 viajes |
| 🌊 Clima Oceánico | Mapas de calor por mes |
| 🔬 Modelo ML | Métricas, importancia de features |

---

## Limitaciones Conocidas

- **R² = 0.678** → el 32% de la varianza de SOG no se explica (RPM, carga, decisiones del capitán no observables en AIS)
- **Fórmula de Admiralty** → aproximación; se requieren noon reports para validación precisa
- **Resolución del grafo 1°** → gruesa para zonas costeras (~60 nm entre nodos)
- **Región limitada** → solo Golfo de México + Costa Este validado
- **24 viajes validados** → muestra pequeña para validación estadística robusta
- **Sin consumo real** → SOG usado como proxy

---

## Trabajo Futuro

- [ ] Incorporar consumo real (noon reports / flowmeters)
- [ ] Aumentar resolución del grafo a 0.5°
- [ ] Explorar LSTM/Transformer para secuencialidad
- [ ] Expansión geográfica (Atlántico, Pacífico)
- [ ] Autenticación JWT en la API
- [ ] Pipeline orquestado con Airflow/Prefect

---

## Documentación

- **[docs/DOCUMENTATION.md](docs/DOCUMENTATION.md)** — Flujo completo del sistema paso a paso
- **[docs/AI_Weather_Routing_Informe_Final.docx](docs/)** — Informe técnico del proyecto
- **[docs/AI_Weather_Routing_Despliegue_Tecnico.docx](docs/)** — Especificaciones de infraestructura

---

## Licencia

MIT License — ver [LICENSE](LICENSE) para detalles.

---

## Autor

Proyecto de Optimización Logística — Equipo multidisciplinario: Data Scientist, Data Engineer y Experto de Dominio Naval.