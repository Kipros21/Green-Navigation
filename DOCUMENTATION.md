# AI Weather Routing — Documentación Técnica

Este documento explica el flujo completo del sistema: desde la ingesta de datos AIS crudos hasta la optimización de rutas en producción. Cada fase incluye decisiones de diseño, trade-offs y métricas de retención.

---

## Índice

1. [Fase 1: Ingesta de Datos](#fase-1-ingesta-de-datos)
2. [Fase 2: Limpieza y Validación](#fase-2-limpieza-y-validación)
3. [Fase 3: Segmentación de Viajes](#fase-3-segmentación-de-viajes)
4. [Fase 4: Enriquecimiento Climático](#fase-4-enriquecimiento-climático)
5. [Fase 5: Feature Engineering](#fase-5-feature-engineering)
6. [Fase 6: Modelado Predictivo](#fase-6-modelado-predictivo)
7. [Fase 7: Optimización de Rutas](#fase-7-optimización-de-rutas)
8. [Fase 8: Validación contra Datos Reales](#fase-8-validación-contra-datos-reales)
9. [Fase 9: Análisis de Sensibilidad](#fase-9-análisis-de-sensibilidad)
10. [Arquitectura de Producción](#arquitectura-de-producción)

---

## Fase 1: Ingesta de Datos

### Fuentes de datos

El sistema integra tres fuentes heterogéneas:

**1. AIS (Automatic Identification System) — NOAA MarineCadastre**

- URL: https://marinecadastre.gov/ais/
- Volumen: ~3,100 millones de pings en el año 2024
- Granularidad: 1 ping cada 2-10 segundos por buque cuando está navegando
- Cobertura: aguas territoriales de Estados Unidos + mar abierto hasta 200 nm
- Formato: archivos CSV mensuales convertidos a Parquet para eficiencia

Los datos AIS contienen dos tipos de información:

- **Logs dinámicos**: MMSI, timestamp, latitud, longitud, SOG (velocidad), COG (rumbo sobre el suelo), Heading (rumbo del casco), Status (estado de navegación)
- **Logs estáticos**: MMSI, IMO, VesselName, VesselType, Length, Width, Draft

Se descargan 24 archivos (12 de logs + 12 de ships) como Parquet mensuales en `data/2024_NOAA_AIS_logs_{01-12}.parquet` y `data/2024_NOAA_AIS_ships_{01-12}.parquet`.

**2. Copernicus Marine Service (CMEMS)**

- URL: https://marine.copernicus.eu/
- Volumen: 11.5 GB en 36 archivos NetCDF (3 datasets × 12 meses)
- Cobertura espacial: bounding box del proyecto [8°N-52°N, -100°W a -60°W]
- Periodo temporal: año 2024 completo
- Resolución espacial: 0.083° (~9 km) para olas y corrientes; 0.25° (~28 km) para viento
- Resolución temporal: 3h (olas), 1h (viento), 6h (corrientes)

Variables extraídas:

| Dataset | Variables | Unidad |
|---|---|---|
| Olas (GLOBAL_ANALYSISFORECAST_WAV) | VHM0, VTM10, VMDR | m, s, ° |
| Viento (WIND_GLO_PHY_L4_MY) | eastward_wind, northward_wind | m/s |
| Corrientes (GLOBAL_ANALYSISFORECAST_PHY) | uo, vo | m/s |

**3. Buques validados (generado)**

Catálogo de 11,936 buques cargueros y tanqueros únicos con dimensiones físicas validadas. Producto del script `01_ships_cleaning.py`.

### Volumen total de datos crudos

```
AIS logs:     ~250 GB (Parquet con snappy compression)
AIS ships:    ~500 MB
Copernicus:   11.5 GB
TOTAL:        ~270 GB
```

### Decisiones de diseño

**¿Por qué NOAA y no datos comerciales de AIS?**

NOAA MarineCadastre es gratuito y cubre aguas de Estados Unidos. Proveedores comerciales (Spire, Orbcomm, exactEarth) ofrecen cobertura global pero cuestan $10K-$100K/año. Para un MVP, NOAA es suficiente. La región Golfo de México + Costa Este tiene alta densidad de tráfico comercial, lo que hace esta zona ideal para validación.

**¿Por qué Copernicus y no NOAA para clima?**

Copernicus ofrece datos oceanográficos más completos (olas, corrientes, viento unificados) con cobertura global uniforme. NOAA tiene mejor cobertura de huracanes pero cobertura oceanográfica fragmentada. Para optimización de rutas, la uniformidad de Copernicus gana.

---

## Fase 2: Limpieza y Validación

### 2.1 Limpieza de buques (`pipeline/01_ships_cleaning.py`)

Objetivo: generar un catálogo confiable de buques únicos con dimensiones válidas.

#### Retención por paso

| Paso | Filtro | Registros | Reducción |
|---|---|---:|---:|
| Inicial | Carga de 12 meses | 540,944 | — |
| 1 | Deduplicación por MMSI (más reciente) | 98,163 | −81.9% |
| 2 | VesselType ∈ [70-74, 80-84] (cargueros/tanqueros) | 12,550 | −87.2% |
| 3 | MMSI válido (9 dígitos, rango [200M-799M]) | 12,547 | −0.02% |
| 4 | IMO válido (formato + check digit) | 12,381 | −1.3% |
| 5 | Dimensiones físicas válidas | 11,936 | −3.6% |

**Decisiones clave:**

- **VesselType 70-74**: cargueros generales, de contenedores, ro-ro, bulk carriers
- **VesselType 80-84**: tanqueros (petróleo, productos químicos, gas licuado)
- Se excluyen: pesqueros, recreativos, pasajeros, remolcadores, servicio público

**Validación del IMO con check digit:**

```python
def validar_imo_check_digit(imo_str):
    # IMO tiene 7 dígitos: los primeros 6 se multiplican por [7,6,5,4,3,2]
    # La suma mod 10 debe igualar el 7º dígito
    digitos = imo_str.replace('IMO', '')
    pesos = [7, 6, 5, 4, 3, 2]
    suma = sum(int(digitos[i]) * pesos[i] for i in range(6))
    return (suma % 10) == int(digitos[6])
```

Esto elimina IMOs dummy (`IMO0000000-0000009`) y errores tipográficos.

**Validación de dimensiones:**

- Length ∈ [50m, 400m] → rango típico de cargueros comerciales
- Width ∈ [10m, 65m] → rango realista (Panamax hasta Triple-E)
- Length > Width → restricción física básica
- Draft ∈ [3m, 25m] → si fuera de rango, se marca como NaN (no se elimina el buque)

El calado se marca como NaN cuando es inválido porque AIS reporta el calado manualmente (el capitán lo actualiza antes de zarpar) y muchos buques lo dejan en 0 o valores default. 34% de los buques tienen Draft NaN.

### 2.2 Limpieza de logs AIS (`pipeline/02_logs_cleaning.py`)

Objetivo: filtrar pings válidos que pertenezcan a los buques del catálogo.

#### Retención mes a mes

De **3,119 millones de pings crudos** a **198 millones de pings limpios** (6.35% retención global).

**Filtros aplicados en orden:**

| # | Filtro | Lógica |
|---|---|---|
| 1 | MMSI válido | Solo MMSIs del catálogo de buques (cargueros/tanqueros) |
| 2 | Coordenadas | LAT ∈ [-90, 90], LON ∈ [-180, 180], excluye (0, 0) |
| 3 | SOG | ∈ [0, 30] nudos |
| 4 | COG + Heading | COG ∈ [0, 360], Heading ∈ [0, 360] (511 → NaN, valor AIS = desconocido) |
| 5 | Status | ∈ [0, 3, 4] (navegación activa, restringida, obligado) |
| 6 | BaseDateTime | Fechas válidas de 2024 |
| 7 | Deduplicación | (MMSI, BaseDateTime) únicos |
| 8 | Saltos espaciales | Velocidad implícita ≤ 35 nudos entre pings consecutivos |

**Detección de saltos imposibles:**

Entre dos pings consecutivos del mismo MMSI se calcula la velocidad implícita:

```
dist_nm = haversine(ping1, ping2)
delta_h = (time2 - time1) / 3600
vel_implícita = dist_nm / delta_h
```

Si `vel_implícita > 35 nudos`, el segundo ping se considera corrupto y se elimina. Esto captura errores de GPS, reportes falsificados, o interpolaciones erróneas del receptor AIS.

**Decisión: ¿por qué Status 0, 3, 4?**

- **Status 0**: "Under way using engine" (navegando con motor)
- **Status 3**: "Restricted maneuverability" (en canal, puerto, esclusa)
- **Status 4**: "Constrained by draught" (calado limitado)

Se excluyen:
- Status 1 (at anchor), Status 5 (moored) → buque detenido, SOG=0 contamina el modelo
- Status 7 (fishing), Status 8 (sailing) → no aplican a cargueros/tanqueros
- Status 9+ (valores reservados o inválidos)

---

## Fase 3: Segmentación de Viajes

### 3.1 Segmentación por gaps temporales (`pipeline/03_trip_segmentation.py`)

Un viaje se define como una secuencia de pings consecutivos del mismo buque sin gaps largos.

**Parámetros:**

- `GAP_HORAS = 6`: si dos pings consecutivos del mismo MMSI distan más de 6 horas, se consideran viajes distintos
- `MIN_DURACION_HORAS = 12`: duración mínima para conservar el viaje
- `MIN_PINGS = 20`: mínimo de pings para que el viaje sea analizable

**Algoritmo:**

```
1. Ordenar pings por (MMSI, BaseDateTime)
2. Calcular delta temporal entre pings consecutivos del mismo MMSI
3. Marcar "nuevo_viaje" cuando delta > GAP_HORAS o primer ping del buque
4. trip_id = cumsum(nuevo_viaje)
```

**Retención:**

- Entrada: 198M pings
- Viajes detectados: 125,218
- Viajes que pasan filtros: 67,830 (54.2%)
- Viajes eliminados: 57,388 (cortos, pocos pings, o velocidad nula)

**Decisión: ¿por qué gap de 6h?**

Las señales AIS pueden perderse por sombra satelital, mantenimiento del transpondedor, o paso bajo estructuras. Un gap de 6h es un compromiso:

- **Gap más corto (2-3h)**: cortaría viajes reales artificialmente (un viaje de 10 días puede tener varios gaps de 4-5h)
- **Gap más largo (12-24h)**: uniría viajes diferentes (un buque puede atracar en un puerto intermedio, cargar/descargar en 12h, y zarpar en otro viaje)

6h captura la mayoría de interrupciones técnicas sin fusionar escalas comerciales.

### 3.2 Filtros adicionales (`pipeline/04_trip_filtering.py`)

Aplicados sobre los 67,830 viajes iniciales:

| Filtro | Descripción | Retención |
|---|---|---:|
| Duración > 24h | Viajes de al menos 1 día completo | 54,123 |
| SOG mean > 1 kn | Velocidad promedio > 1 nudo (buque realmente navegando) | 52,891 |
| SOG max > 1 kn | Al menos un ping con velocidad real | 52,891 |

Esto elimina viajes donde el buque estuvo fondeado o en un muelle pero con transpondedor activo.

### 3.3 Filtro geográfico regional (`pipeline/05_region_filtering.py`)

Bounding box del proyecto:

```python
BOUNDING_BOX = {
    "lat_min": 8,   # Norte de Panamá
    "lat_max": 52,  # Sur de Terranova
    "lon_min": -100,  # Este de Texas
    "lon_max": -60,   # Oeste de las Bermudas
}
```

**Criterio**: origen Y destino del viaje deben estar dentro del bounding box. Esto permite:

- Descargar datos climáticos acotados (no todo el océano global)
- Validar contra una región con alta densidad de tráfico
- Reducir el tiempo de procesamiento

**Retención:**

- Entrada: 52,891 viajes
- En región: 49,013 viajes (92.7%)
- Pings en región: 90.1 millones

---

## Fase 4: Enriquecimiento Climático

### 4.1 Descarga de Copernicus (`pipeline/06_copernicus_download.py`)

Cada mes de 2024 se descarga como NetCDF usando `copernicusmarine`:

```python
copernicusmarine.subset(
    dataset_id="cmems_mod_glo_wav_anfc_0.083deg_PT3H-i",
    variables=["VHM0", "VTM10", "VMDR"],
    minimum_longitude=-100, maximum_longitude=-60,
    minimum_latitude=8, maximum_latitude=52,
    start_datetime=f"2024-{mes:02d}-01T00:00:00",
    end_datetime=f"2024-{mes:02d}-{último_día}T23:59:59",
)
```

Total: 36 archivos (3 datasets × 12 meses) = 11.5 GB.

### 4.2 Space-Time Matching (`pipeline/07_space_time_matching.py`)

El paso más costoso computacionalmente: asignar las condiciones climáticas exactas a cada ping AIS.

**Algoritmo: interpolación bilineal + temporal**

Para cada ping (LAT, LON, timestamp) y cada dataset:

```python
valores = ds.interp(
    latitude=ping_lat,
    longitude=ping_lon,
    time=ping_time,
    method="linear"  # bilineal en espacio, lineal en tiempo
)
```

`xarray.interp` hace automáticamente:
1. Encuentra las 4 celdas espaciales más cercanas en la grilla
2. Para cada una, encuentra los 2 timestamps más cercanos
3. Interpola en ambas dimensiones

**Performance:**

- 90.1M pings × 7 variables (VHM0, VTM10, VMDR, wind_u, wind_v, current_u, current_v)
- Procesamiento en chunks de 500K pings (evita picos de memoria)
- Tiempo total: ~20 minutos en hardware estándar (32 GB RAM)

**Calidad del matching:**

| Variable | NaN rate global |
|---|---:|
| VHM0 (olas) | 0.3% |
| VTM10 | 0.3% |
| VMDR | 0.3% |
| wind_u / wind_v | 0.01% |
| current_u / current_v | 2.1% |

Los NaN vienen de pings en costa o bahías donde los datasets satelitales tienen resolución limitada. Se manejan en el feature engineering.

---

## Fase 5: Feature Engineering

### 5.1 Generación de features (`pipeline/08_feature_engineering.py`)

A partir de los pings enriquecidos, se derivan 25 features para el modelo:

#### Categoría 1: Olas (5 features)

| Feature | Fórmula | Descripción |
|---|---|---|
| `VHM0` | (raw) | Altura significante de olas (m) |
| `VTM10` | (raw) | Periodo medio de olas (s) |
| `wave_rel_angle` | `\|Heading - VMDR\|` con wrap 360 | Ángulo relativo buque-olas [0°-180°] |
| `VHM0_x_wave_angle` | `VHM0 × cos(wave_rel_angle)` | Proyección vectorial |
| `VHM0_squared` | `VHM0²` | Resistencia cuadrática |

#### Categoría 2: Viento (5 features)

| Feature | Fórmula |
|---|---|
| `wind_speed` | `√(wind_u² + wind_v²)` |
| `wind_rel_angle` | ángulo relativo buque-viento |
| `wind_head_component` | `wind_speed × cos(wind_rel_angle)` |
| `wind_x_angle` | igual que head_component |
| `wind_squared` | `wind_speed²` |

#### Categoría 3: Corrientes (4 features)

| Feature | Fórmula |
|---|---|
| `current_speed` | `√(current_u² + current_v²)` |
| `current_rel_angle` | ángulo relativo buque-corriente |
| `current_head_component` | `current_speed × cos(current_rel_angle)` |
| `current_x_angle` | igual que head_component |

#### Categoría 4: Combinaciones (2 features)

| Feature | Fórmula |
|---|---|
| `wave_wind_combined` | `VHM0 × wind_speed` |
| `beaufort` | `round(wind_speed / 1.5)` clampeado en [0, 12] |

#### Categoría 5: Buque (7 features)

| Feature | Fórmula |
|---|---|
| `Length` | (raw) — eslora en metros |
| `Width` | (raw) — manga en metros |
| `Draft` | (raw) — calado en metros |
| `length_width_ratio` | `Length / Width` |
| `beam_draft_ratio` | `Width / Draft` |
| `displacement_proxy` | `Length × Width × Draft` |
| `is_tanker` | 1 si VesselType ≥ 80, 0 si carguero |

#### Categoría 6: Contextuales (2 features)

| Feature | Fórmula |
|---|---|
| `wave_sector` | 0 si ángulo ≤ 45° (proa), 1 si ≤ 135° (través), 2 si > 135° (popa) |
| `month` | Mes del timestamp (1-12) |

### 5.2 Decisiones de feature engineering

**¿Por qué ángulos relativos en lugar de absolutos?**

Un viento de 15 m/s del norte afecta distinto a un buque que va al norte (viento de popa) que a uno que va al sur (viento de proa). El ángulo relativo captura la física real de la resistencia.

**¿Por qué proyecciones vectoriales (`head_component`)?**

`wind_speed × cos(wind_rel_angle)` da la componente del viento en el eje del buque:

- Positivo: viento de proa (resistencia aumenta)
- Negativo: viento de popa (empuja al buque)
- Cerca de 0: viento por el través (efecto lateral menor)

Esta transformación lineal le facilita el trabajo al modelo.

**¿Por qué features cuadráticas (`VHM0_squared`, `wind_squared`)?**

La resistencia hidrodinámica crece cuadráticamente con la velocidad relativa. Aunque XGBoost puede aprender no-linealidades, darle explícitamente la feature acelera la convergencia y reduce el error en los bordes.

**¿Por qué `displacement_proxy = L × W × D` sin el coeficiente de bloque?**

El Cb depende del tipo de buque (0.65 para cargueros, 0.75 para tanqueros). Pero ya tenemos `is_tanker` como feature. El modelo aprende solo la corrección por tipo sin que la hardcodeemos.

### 5.3 Dataset final

- **90.1M pings** × 25 features + SOG (target)
- Se excluyen pings con Heading NaN (no se pueden calcular ángulos relativos): ~30% de pérdida
- Pings válidos para modelo: **69.1M**

---

## Fase 6: Modelado Predictivo

### 6.1 Entrenamiento (`modeling/model_improved.py`)

**Objetivo:** predecir SOG (Speed Over Ground) dado el estado climático y las características del buque. Este modelo actúa como "Digital Twin" — un simulador que estima cómo navegaría un buque específico bajo condiciones específicas.

**Setup:**

```python
Sample size: 8,000,000 pings (subset de 69.1M)
Train/Test: 80/20 estratificado
Random state: 42
Filtro adicional: SOG > 2 kn (eliminar buques casi detenidos)
```

**Algoritmos probados:**

| Modelo | Config | R² test | RMSE | MAE | Tiempo |
|---|---|---:|---:|---:|---:|
| Baseline XGB | 500 trees, depth 8 | 0.5197 | 3.57 | 2.70 | 5 min |
| V2a: más estimadores | 1500 trees, depth 8, lr 0.05 | 0.6487 | 2.21 | 1.55 | 18 min |
| V2b: más profundidad | 1500 trees, depth 10, lr 0.03 | **0.6783** | **2.01** | **1.39** | 25 min |
| V2c: lr bajo | 3000 trees, depth 8, lr 0.01 | 0.6654 | 2.09 | 1.44 | 45 min |

**Modelo seleccionado: V2b (XGBoost con depth=10)**

```python
xgb.XGBRegressor(
    n_estimators=1500,
    max_depth=10,
    learning_rate=0.03,
    subsample=0.7,
    colsample_bytree=0.7,
    min_child_weight=15,
    reg_alpha=0.5,
    reg_lambda=2.0,
    tree_method='hist',
    early_stopping_rounds=30,
)
```

### 6.2 Interpretación del R² = 0.678

El modelo explica el 67.8% de la varianza de SOG. El 32.2% restante corresponde a factores **no observables en AIS**:

- RPM del motor (decisión del capitán/ETA commercial)
- Carga real del buque (lastre vs carga)
- Suciedad del casco (biofouling)
- Estado de mantenimiento del motor
- Microclima no capturado por resolución de Copernicus
- Tipo de combustible usado

**Contexto de la métrica:**

- RMSE de 2.01 nudos sobre buques que navegan a 8-14 kn = error del **14-25%**
- Este error se **amplifica al cubo** en la fórmula de Admiralty (P ∝ V³)
- Un error de 15% en SOG → error de ~52% en potencia → error significativo en consumo

Por esto el sistema es conservador: usa el SOG predicho como **referencia** y combina con la fórmula de Admiralty estándar de la industria.

### 6.3 Feature importance (top 10)

| Feature | Importancia | Categoría |
|---|---:|---|
| beam_draft_ratio | 18.2% | Buque |
| wave_rel_angle | 14.8% | Clima |
| VHM0 | 13.1% | Clima |
| wind_head_component | 9.8% | Clima |
| displacement_proxy | 8.7% | Buque |
| VHM0_squared | 7.2% | Clima |
| current_head_component | 5.8% | Clima |
| wind_speed | 4.4% | Clima |
| length_width_ratio | 3.8% | Buque |
| VHM0 × wave_angle | 3.3% | Interacción |

**Distribución por categoría:**

- Clima: 58.4%
- Buque: 30.7%
- Interacción: 3.3%
- Otros (15 vars): 7.6%

El clima domina (como se esperaba). Las variables del buque contribuyen significativamente, especialmente los ratios que capturan la hidrodinámica.

### 6.4 Análisis de error por rango de SOG

| Rango SOG (kn) | MAE | RMSE | Bias | Observación |
|---|---:|---:|---:|---|
| 2-5 | 4.09 | 4.94 | -0.5 | Alto error — buques maniobrando |
| 5-8 | 2.53 | 3.10 | -0.3 | Moderado |
| 8-10 | 1.28 | 1.68 | -0.1 | Bueno |
| **10-12** | **0.78** | **1.06** | **0.0** | Óptimo — velocidad de crucero |
| 12-15 | 1.04 | 1.33 | 0.2 | Bueno |
| 15-20 | 1.78 | 2.25 | 0.5 | Moderado |
| 20-30 | 2.40 | 3.09 | 0.8 | Alto — buques rápidos atípicos |

El modelo es más preciso en **el rango 10-12 kn**, que es donde navegan el 60% de los viajes comerciales (velocidad económica de cargueros). En los extremos el error crece porque:

- **SOG bajo (2-5 kn)**: buques maniobrando cerca de puertos, condiciones atípicas
- **SOG alto (20-30 kn)**: buques rápidos (ropax, portacontenedores express) subrepresentados

---

## Fase 7: Optimización de Rutas

### 7.1 Construcción del grafo oceánico

El océano se discretiza en una grilla de nodos:

```python
BOUNDING_BOX = {"lat_min": 8, "lat_max": 52, "lon_min": -100, "lon_max": -60}
GRAPH_RESOLUTION = 1.0  # grados
```

Total nodos: 45 lat × 41 lon = **1,845 nodos** (antes del filtro de tierra).

**Conectividad:** cada nodo se conecta con vecinos dentro de un radio de 2° (8 direcciones + diagonales extendidas), lo que da:

```python
offsets = [(di, dj) for di in range(-2, 3) for dj in range(-2, 3) if not (di==0 and dj==0)]
# 24 vecinos posibles por nodo
```

Esta conectividad permite rutas curvas suaves sin saltos de más de ~140 nm.

### 7.2 Filtro de tierra (`optimization/land_filter.py`)

Objetivo: eliminar nodos sobre tierra para evitar rutas absurdas.

**Algoritmo:** un nodo es "mar" si los datasets de olas o corrientes de Copernicus tienen datos válidos en su entorno.

```python
def es_mar(nodo_lat, nodo_lon, radius=0.45):
    # Check olas
    cells = ds_waves.sel(lat=slice(nodo_lat-radius, nodo_lat+radius),
                         lon=slice(nodo_lon-radius, nodo_lon+radius))
    valid_ratio = (~np.isnan(cells.VHM0)).mean()
    if valid_ratio > 0.5:
        return True
    # Si olas dice tierra, segunda opinión con corrientes
    cells = ds_currents.sel(...)
    return valid_ratio_currents > 0.5
```

**¿Por qué radio de 0.45° y no 0.5°?**

Con 0.5° algunos nodos costeros se clasifican como mar cuando están sobre tierra (el radio abarca celdas oceánicas cercanas). Con 0.45° se es más estricto y se evita este falso positivo.

**Resultado:**

- Total nodos: 1,845
- Clasificados como mar: 1,237 (67%)
- Clasificados como tierra: 608 (33%)

Validación manual contra puntos conocidos: 15/15 correctos (Houston tierra, Miami mar, Atlanta tierra, etc.).

### 7.3 Función de costo

Para cada arista del grafo (nodo_a → nodo_b), el costo se calcula así:

```python
def costo_arista(node_a, node_b, timestamp, buque, w_fuel, w_time):
    # 1. Distancia y rumbo
    dist_nm = haversine_nm(node_a, node_b)
    heading = bearing(node_a, node_b)
    
    # 2. Predicción de SOG usando XGBoost
    mid_lat, mid_lon = (node_a + node_b) / 2
    sog_pred = model.predict(features(mid_lat, mid_lon, timestamp, buque))
    
    # 3. Tiempo y consumo
    tiempo_h = dist_nm / sog_pred
    displacement = estimar_desplazamiento(buque)
    consumo_ton = estimar_consumo_horario(sog_pred, displacement) * tiempo_h
    
    # 4. Costo combinado
    return w_fuel * consumo_ton + w_time * tiempo_h
```

**Pesos por defecto:**

- `w_fuel = 0.7`: prioriza ahorro de combustible (70%)
- `w_time = 0.3`: considera tiempo (30%)

El usuario puede ajustar estos pesos según su prioridad operativa:

- `(1.0, 0.0)`: solo fuel (ecológico)
- `(0.5, 0.5)`: balanceado
- `(0.0, 1.0)`: solo tiempo (carga perecedera)

### 7.4 Algoritmo A*

Implementación manual en `src/optimizer.py` usando `heapq`:

```python
def optimizar_ruta(origen, destino, buque, timestamp, ...):
    open_set = [(0, origen)]
    came_from = {}
    g_score = {origen: 0}
    timestamps_map = {origen: timestamp}  # ← clave: timestamp se propaga
    
    while open_set:
        _, current = heappop(open_set)
        
        if current == destino:
            break
        if nodes_explored > MAX_NODOS_ASTAR:
            break  # hard stop
        
        current_time = timestamps_map[current]
        
        for neighbor in vecinos(current):
            if neighbor not in nodos_navegables:
                continue  # filtro de tierra
            
            costo_arista = calcular_costo(current, neighbor, current_time, buque)
            tentative_g = g_score[current] + costo_arista
            
            if tentative_g < g_score.get(neighbor, inf):
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                # Actualizar timestamp (propaga el tiempo acumulado)
                timestamps_map[neighbor] = current_time + tiempo_arista
                # Heurística: distancia ortodrómica al destino
                f = tentative_g + haversine_nm(neighbor, destino) * 0.01
                heappush(open_set, (f, neighbor))
    
    return reconstruir_path(came_from, destino)
```

**Peculiaridad: propagación de timestamps**

A* clásico asume que los costos de aristas son fijos. Aquí **los costos dependen del tiempo** (el clima cambia por hora). La solución:

- Cada nodo se anota con su timestamp de llegada
- Al expandir un vecino, se calcula el tiempo de viaje en esa arista
- El timestamp del vecino = timestamp actual + tiempo de arista
- Al calcular el costo de la siguiente arista, se usa el clima en ese timestamp

Esto es una aproximación (no garantiza optimalidad estricta si hay loops), pero funciona bien en la práctica porque el clima cambia despacio y las rutas marítimas son mayormente monotónicas.

**Parámetros:**

- `MAX_NODOS_ASTAR = 3000`: límite duro para evitar búsqueda infinita
- `heurística = haversine × 0.01`: muy conservadora (se multiplica por 0.01 porque el costo real es en toneladas, no nm). Garantiza admisibilidad.

**Performance típico:**

- Houston → Miami: 400-600 nodos explorados, 3-5 min
- Houston → Nueva York: 800-1200 nodos, 8-15 min
- El 90% del tiempo se va en `model.predict()` — 1 predicción por arista explorada

### 7.5 Fórmula de consumo (Admiralty)

Se usa la fórmula estándar de la Royal Navy (Admiralty):

```
P (kW) = Δ^(2/3) × V³ / C
FC (ton/h) = SFC × P
```

Con valores calibrados:

```python
C_admiralty = 500    # Coeficiente de Admiralty (rango 400-600 para cargueros modernos)
SFC = 0.000185       # Specific Fuel Consumption (ton/kWh para diésel lento)
```

**Desplazamiento:**

```python
def estimar_desplazamiento(L, W, D, is_tanker):
    Cb = 0.75 if is_tanker else 0.65  # coeficiente de bloque
    rho_agua = 1.025  # ton/m³
    return Cb * L * W * D * rho_agua
```

**Emisiones de CO2:**

```python
CO2 = FC × 3.114  # factor IMO para HFO (Heavy Fuel Oil)
```

---

## Fase 8: Validación contra Datos Reales

### 8.1 Metodología (`validation/validation_vs_real.py`)

Objetivo: demostrar el ahorro real comparando rutas optimizadas contra lo que **realmente hicieron** los buques en 2024.

**Procedimiento:**

1. Seleccionar 8 pares de puertos representativos:
   - Houston → Miami, Houston → Tampa, Houston → Jacksonville
   - Nueva Orleans → Miami, Nueva Orleans → Tampa
   - Norfolk → Jacksonville, Houston → Nueva York
   - Corpus Christi → Houston

2. Para cada par, encontrar viajes históricos cuyo origen y destino estén a ≤90 nm de los puertos.

3. Seleccionar hasta 10 viajes por par (más cercanos a la duración mediana).

4. Para cada viaje seleccionado:
   - **Ruta real**: calcular consumo ping a ping usando SOG real del AIS + Admiralty
   - **Ruta optimizada**: ejecutar A* con clima del mismo mes
   - **Comparar**: consumo real vs optimizado

**Muestra final:** 24 viajes analizados.

### 8.2 Segmentación: rutas comparables vs desvíos

Una preocupación honesta es que algunos viajes reales incluyen escalas intermedias o cabotaje, lo que infla artificialmente el "ahorro". Para ser transparentes, se segmenta:

```python
ratio_dist = real_dist_nm / opt_dist_nm
tipo_ruta = "comparable" if ratio_dist ≤ 1.35 else "con_desvío"
```

- **Comparable** (12 viajes): distancia real ≤ 1.35× optimizada. Ahorro atribuible a clima.
- **Con desvío** (12 viajes): distancia real > 1.35× optimizada. Parte del ahorro es por ineficiencia de ruta original (escalas).

### 8.3 Resultados

| Par de puertos | Viajes | Tipo | Ahorro mediano | USD/viaje |
|---|---:|---|---:|---:|
| Houston → Tampa | 3 | Comparable | 25.0% | $8,433 |
| Nva Orleans → Tampa | 2 | Comparable | 30.2% | $5,318 |
| Houston → Miami | 3 | Comparable | 39.9% | $25,240 |
| Norfolk → Jacksonville | 4 | Comparable | 43.5% | $17,881 |
| Houston → Nva York | 2 | Desvío | 52.6% | $92,275 |
| Houston → Jacksonville | 3 | Desvío | 66.9% | $62,685 |
| Nva Orleans → Miami | 4 | Desvío | 71.5% | $52,409 |
| Corpus Christi → Houston | 3 | Desvío | 73.7% | $10,695 |

**Métricas globales:**

- 100% de viajes mostraron ahorro
- Ahorro mediano global: **46.9%**
- Ahorro conservador (solo comparables): **~30%**
- Ahorro total en los 24 viajes: **$824,810 USD**

**Interpretación honesta:**

El 47% global es engañoso porque incluye rutas donde el buque iba por escalas. El **30% de rutas comparables** es la cifra defendible: ese ahorro es directamente atribuible a optimización climática. El 46.9% agregado es útil para estimar el potencial total de la flota (incluye eliminar ineficiencias de ruteo además de clima).

---

## Fase 9: Análisis de Sensibilidad

### 9.1 Estacionalidad (`validation/sensitivity_analysis.py`)

Se optimiza Houston → Miami en los 12 meses del año con el mismo buque de referencia:

| Mes | Combustible (ton) | Tiempo (h) | SOG medio | VHM0 medio | Ahorro vs Orto |
|---|---:|---:|---:|---:|---:|
| Enero | 41.2 | 82 | 10.0 | 1.8 | +7.8% |
| Febrero | 48.4 | 88 | 10.9 | 2.1 | -8.2% |
| Marzo | 46.3 | 87 | 10.8 | 1.9 | -3.6% |
| Abril | 43.2 | 83 | 10.1 | 1.7 | +3.3% |
| Mayo | 46.4 | 85 | 10.6 | 1.6 | -3.8% |
| Junio | 45.4 | 80 | 10.5 | 1.8 | -1.6% |
| Julio | 46.6 | 84 | 10.6 | 1.5 | -4.3% |
| Agosto | 44.5 | 85 | 10.3 | 1.6 | +0.5% |
| Septiembre | 47.0 | 87 | 10.6 | 1.9 | -5.1% |
| **Octubre** | **35.7** | 77 | 9.0 | 2.0 | **+20.2%** |
| Noviembre | 38.5 | 79 | 9.9 | 2.1 | +13.9% |
| Diciembre | 38.6 | 81 | 9.9 | 2.1 | +13.7% |

**Hallazgos:**

- Mejor mes: **Octubre** (35.7 ton)
- Peor mes: **Febrero** (48.4 ton)
- Variación: **36%** entre mejor y peor mes
- Diferencia económica: **$7,620 USD/viaje** (Oct vs Feb @$600/ton)

**Insight:** operar con rutas fijas está perdiendo un tercio del potencial de ahorro. Los patrones son específicos por ruta: Houston→Miami es óptima en Q4 mientras que Norfolk→Jacksonville lo es en Q1.

### 9.2 Frontera de Pareto (fuel vs tiempo)

Con 11 combinaciones de pesos para Houston → Miami en junio:

| w_fuel | w_time | Fuel (ton) | Tiempo (h) | USD |
|---:|---:|---:|---:|---:|
| 1.0 | 0.0 | 41.7 | 93 | $25,002 |
| 0.9 | 0.1 | 42.0 | 92 | $25,200 |
| 0.8 | 0.2 | 42.7 | 90 | $25,596 |
| **0.7** | **0.3** | **45.4** | **80** | **$27,255** |
| 0.6 | 0.4 | 45.4 | 80 | $27,255 |
| 0.5 | 0.5 | 45.4 | 80 | $27,255 |
| 0.4 | 0.6 | 46.8 | 78 | $28,080 |
| 0.3 | 0.7 | 49.8 | 77 | $29,854 |
| 0.2 | 0.8 | 53.2 | 76 | $31,920 |
| 0.1 | 0.9 | 59.1 | 75 | $35,460 |
| 0.0 | 1.0 | 66.6 | 74 | $39,962 |

**Trade-off:**

- Priorizar 100% fuel: 41.7 ton, 93h
- Priorizar 100% tiempo: 66.6 ton, 74h
- **Diferencia: +60% fuel por -20% tiempo** ($14,960 adicionales)

**Sweet spot operativo:** pesos 0.5-0.7 producen rutas casi idénticas (plateau). El operador no necesita afinar con precisión quirúrgica — cualquier valor en ese rango da resultados similares.

---

## Arquitectura de Producción

### Componentes

**1. Optimizer Service (FastAPI)**

- Expone endpoints REST en puerto 8001 (interno)
- Carga modelo XGBoost + sea_mask en memoria al iniciar
- Cache de clima por mes en memoria (lazy loading)
- Integración con Redis para cache de rutas
- Instrumentado con Prometheus (latencia, throughput, errores)
- 2 workers Uvicorn por defecto

**2. Dashboard (Streamlit)**

- Puerto 8501 (interno)
- 6 páginas: Optimización, Validación, Sensibilidad, Flota, Clima, Modelo
- Consume la API del Optimizer vía HTTP interno
- Cache de Streamlit para datos estáticos

**3. Climate Updater (Python + cron)**

- Descarga forecast Copernicus cada 6 horas
- Bounding box: región del proyecto
- Horizonte: 10 días forward
- Notifica al Optimizer vía `/api/v1/reload-climate`
- Gestiona limpieza automática de forecasts > 48h

**4. Redis (Cache)**

- Cache de rutas optimizadas con TTL de 1 hora
- Key determinística: hash MD5 de parámetros relevantes
- Max memory: 256 MB con política LRU
- Graceful degradation: si Redis falla, el sistema sigue operando sin cache

**5. Nginx (Reverse Proxy)**

- Punto único de entrada en puerto 8080
- Rutea `/api/*` al Optimizer, `/` al Dashboard
- Soporta websockets para Streamlit
- Permite rate limiting y SSL termination (futuro)

**6. Prometheus + Grafana (Monitoreo)**

- Prometheus scrape cada 15s del endpoint `/metrics` del Optimizer
- Retención de métricas: 30 días
- Grafana con dashboard pre-provisionado:
  - Rutas totales, cache hit rate, error rate
  - Latencia p50/p95/p99
  - Distribución de ahorros
  - Meses de clima cargados

### Métricas expuestas

**Counters:**
- `routes_optimized_total{status, cache_hit}` — total de rutas optimizadas
- `http_requests_total{handler, method, status}` — tráfico HTTP

**Histograms:**
- `optimization_duration_seconds` — distribución de tiempos de optimización
- `fuel_savings_percent` — distribución de ahorros calculados

**Gauges:**
- `climate_months_cached` — meses de clima en memoria

### Flujo de una solicitud

```
1. Usuario → Nginx (8080) → Dashboard (Streamlit)
2. Dashboard llena formulario y llama POST /api/v1/optimize
3. Nginx rutea al Optimizer (8001)
4. Optimizer verifica cache en Redis (hash de parámetros)
   ├─ HIT: retorna respuesta cacheada (<100ms)
   └─ MISS: continúa
5. Carga clima del mes (lazy cache en memoria)
6. Ejecuta A* con modelo XGBoost (~3-5 min)
7. Calcula comparación ortodrómica
8. Guarda resultado en Redis (TTL 1h)
9. Actualiza métricas Prometheus
10. Retorna JSON → Dashboard → Usuario
```

### Reentrenamiento del modelo (futuro)

Estrategia propuesta:

- Frecuencia: trimestral (cada 3 meses)
- Datos: rolling window de últimos 24 meses
- Validación: hold-out del último mes + métricas R², RMSE, MAE
- Criterio: R² ≥ 0.65, RMSE ≤ 2.5 kn (no peor que actual)
- A/B testing: 10% del tráfico al modelo nuevo durante 1 semana antes de promover
- Rollback: conservar modelo anterior si no cumple criterios

---

## Limitaciones del Sistema

### Del modelo

- R² = 0.678 → 32% de varianza no explicada por factores no observables
- Error de 2 nudos en SOG se amplifica al cubo en consumo
- Validado solo para cargueros y tanqueros (no aplicable a pasajeros, pesqueros)

### De los datos

- Cobertura: Golfo de México + Costa Este (no global)
- Resolución temporal de Copernicus: 1-6 horas (no captura tormentas rápidas)
- Resolución espacial: 0.083° (~9 km) — fino para mar abierto, grueso para zonas costeras

### Del optimizador

- Resolución del grafo: 1° (~60 nm entre nodos) — gruesa para maniobras portuarias
- A* con max_nodos = 3000 puede abortar rutas transatlánticas
- Filtro de tierra basado en Copernicus (no batimetría real) — puede bloquear canales

### Operacionales

- Sin autenticación en la API (MVP)
- Sin rate limiting por usuario
- Modelo estático (no se reentrena automáticamente)
- Sin alerting automático sobre data drift

---

## Roadmap de Mejoras

| Prioridad | Mejora | Impacto |
|---|---|---|
| Alta | Consumo real de noon reports | Validación precisa (vs Admiralty) |
| Alta | Autenticación JWT en API | Seguridad producción |
| Media | Resolución de grafo a 0.5° | Mejor calidad en costas |
| Media | LSTM/Transformer | Capturar secuencialidad temporal |
| Media | Expansión geográfica | Apto para rutas globales |
| Baja | A/B testing automático | Reducir riesgo de rollout |
| Baja | Airflow/Prefect orchestration | Automatizar pipeline |

---

## Referencias

- **AIS specification**: ITU-R M.1371-5
- **Copernicus Marine Service**: https://marine.copernicus.eu/
- **NOAA MarineCadastre**: https://marinecadastre.gov/ais/
- **IMO GHG Study 2020**: Cuarto estudio de gases de efecto invernadero
- **Admiralty formula**: *Principles of Naval Architecture* (SNAME, 1988)
- **XGBoost**: Chen & Guestrin (2016) — "XGBoost: A Scalable Tree Boosting System"
- **A* algorithm**: Hart, Nilsson, Raphael (1968)

---

*Este documento se actualiza con cada versión mayor del sistema. Última actualización: v1.0 (Marzo 2026).*