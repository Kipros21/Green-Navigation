import pandas as pd
import numpy as np
import xarray as xr
import networkx as nx
import joblib
import time
import os
import gc
from heapq import heappush, heappop

# CONFIGURACIÓN
MODEL_DIR = "models"
COPERNICUS_DIR = "data/copernicus"
OUTPUT_DIR = "data"
os.makedirs(f'{OUTPUT_DIR}/routing', exist_ok=True)

# CARGAR MODELO Y FEATURES

print(f"FASE 3: ESTIMACIÓN DE CONSUMO + OPTIMIZACIÓN DE RUTAS")

model = joblib.load(f'{MODEL_DIR}/best_model_v2.pkl')
features_list = pd.read_csv(f'{MODEL_DIR}/features_v2.csv', header=None)[0].tolist()
print(f"Modelo cargado: best_model_v2.pkl")
print(f"Features: {len(features_list)}")

# Cargar ships para tener datos de buques
ships = pd.read_parquet('data/ships_clean.parquet')

# PARTE 1: ESTIMACIÓN DE CONSUMO DE COMBUSTIBLE
# Fórmula del Almirantazgo (Admiralty Formula)
#
# Consumo horario (ton/h) = k * V^3
# donde:
#   V = velocidad en nudos (SOG)
#   k = coeficiente que depende del desplazamiento del buque
#
# Desplazamiento aproximado:
#   Δ = Cb * L * B * T * ρ_agua
#   Cb (coef de bloque) ≈ 0.65 para cargueros, 0.75 para tanqueros
#   ρ_agua = 1.025 ton/m³
#
# Coeficiente Admiralty típico:
#   C_adm = Δ^(2/3) * V^3 / P
#   donde P es la potencia (kW)
#
# Simplificación práctica:
#   FC (ton/h) = SFC * P / 1000
#   P ∝ Δ^(2/3) * V^3 / C_adm
#
# Para nuestro caso usamos una aproximación calibrada:
#   FC (ton/h) = alpha * Δ^(2/3) * V^3 / C_adm
#
# Con valores típicos de la industria:
#   C_adm ≈ 400-600 para cargueros/tanqueros modernos
#   SFC (consumo específico) ≈ 0.000185 ton/kWh (motor diésel lento)

def estimar_desplazamiento(length, width, draft, is_tanker):
    """
    Estima el desplazamiento del buque en toneladas.
    Cb = coeficiente de bloque (0.65 carguero, 0.75 tanquero)
    """
    cb = np.where(is_tanker == 1, 0.75, 0.65)
    rho = 1.025  # ton/m³ agua de mar
    displacement = cb * length * width * draft * rho
    return displacement


def estimar_consumo_horario(sog, displacement, c_admiralty=500):
    """
    Estima el consumo de combustible en toneladas por hora.
    
    Parámetros:
    - sog: velocidad en nudos
    - displacement: desplazamiento en toneladas
    - c_admiralty: coeficiente de Almirantazgo (400-600 típico)
    
    Retorna: consumo en toneladas/hora
    """
    # Potencia requerida (kW)
    power = (displacement ** (2/3)) * (sog ** 3) / c_admiralty
    
    # Consumo específico (ton/kWh) para motor diésel lento
    sfc = 0.000185
    
    # Consumo horario (ton/h)
    fc = sfc * power
    
    return fc


def estimar_co2(consumo_combustible):
    """
    Estima emisiones de CO2 en toneladas.
    Factor de emisión: 3.114 ton CO2 / ton fuel (HFO - Heavy Fuel Oil)
    Fuente: IMO Fourth GHG Study 2020
    """
    return consumo_combustible * 3.114

# PARTE 2: CONSTRUCCIÓN DEL GRAFO OCEÁNICO

def crear_grilla_oceanica(lat_min, lat_max, lon_min, lon_max, resolucion=1.0):
    """
    Crea una grilla de nodos sobre el océano.
    Resolución en grados (1° ≈ 60 millas náuticas).
    """
    lats = np.arange(lat_min, lat_max + resolucion, resolucion)
    lons = np.arange(lon_min, lon_max + resolucion, resolucion)
    
    nodos = []
    for lat in lats:
        for lon in lons:
            nodos.append((round(lat, 2), round(lon, 2)))
    
    return nodos, lats, lons


def haversine_nm(lat1, lon1, lat2, lon2):
    """Distancia en millas náuticas."""
    R = 3440.065
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    c = 2 * np.arcsin(np.sqrt(a))
    return R * c


def bearing(lat1, lon1, lat2, lon2):
    """Rumbo inicial en grados (0-360)."""
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlon = lon2 - lon1
    x = np.sin(dlon) * np.cos(lat2)
    y = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dlon)
    brng = np.degrees(np.arctan2(x, y))
    return (brng + 360) % 360


def construir_grafo(nodos, lats, lons, resolucion=1.0, max_conexion=2):
    """
    Construye un grafo conectando cada nodo con sus vecinos
    dentro de max_conexion * resolución.
    
    Cada nodo se conecta con vecinos en 8 direcciones (más diagonales).
    """
    G = nx.DiGraph()
    
    # Crear set de nodos para búsqueda rápida
    nodos_set = set(nodos)
    
    for nodo in nodos:
        G.add_node(nodo)
    
    # Conectar con vecinos
    offsets = []
    for di in range(-max_conexion, max_conexion + 1):
        for dj in range(-max_conexion, max_conexion + 1):
            if di == 0 and dj == 0:
                continue
            offsets.append((di * resolucion, dj * resolucion))
    
    edges = []
    for lat, lon in nodos:
        for dlat, dlon in offsets:
            vecino = (round(lat + dlat, 2), round(lon + dlon, 2))
            if vecino in nodos_set:
                dist = haversine_nm(lat, lon, vecino[0], vecino[1])
                brng = bearing(lat, lon, vecino[0], vecino[1])
                edges.append((
                    (lat, lon), vecino,
                    {'distance_nm': dist, 'bearing': brng}
                ))
    
    G.add_edges_from(edges)
    return G


def predecir_condiciones_arista(
    model, features_list,
    lat_from, lon_from, lat_to, lon_to,
    ds_waves, ds_wind, ds_currents,
    timestamp, buque
):
    """
    Para una arista del grafo, predice la velocidad del buque (SOG)
    y estima el consumo de combustible.
    
    Usa el punto medio de la arista para obtener condiciones climáticas.
    """
    # Punto medio de la arista
    lat_mid = (lat_from + lat_to) / 2
    lon_mid = (lon_from + lon_to) / 2
    
    # Rumbo de la arista
    heading = bearing(lat_from, lon_from, lat_to, lon_to)
    
    # Interpolar condiciones climáticas en el punto medio
    try:
        waves = ds_waves.interp(
            latitude=lat_mid, longitude=lon_mid, time=timestamp,
            method='linear'
        )
        VHM0 = float(waves['VHM0'].values)
        VTM10 = float(waves['VTM10'].values)
        VMDR = float(waves['VMDR'].values)
    except:
        VHM0, VTM10, VMDR = 1.0, 6.0, 180.0  # Valores por defecto
    
    try:
        wind = ds_wind.interp(
            latitude=lat_mid, longitude=lon_mid, time=timestamp,
            method='linear'
        )
        wind_u = float(wind['eastward_wind'].values)
        wind_v = float(wind['northward_wind'].values)
    except:
        wind_u, wind_v = 0.0, 0.0
    
    try:
        curr = ds_currents.interp(
            latitude=lat_mid, longitude=lon_mid, time=timestamp,
            method='linear'
        )
        current_u = float(curr['uo'].values)
        current_v = float(curr['vo'].values)
    except:
        current_u, current_v = 0.0, 0.0
    
    # Calcular features derivadas
    wind_speed = np.sqrt(wind_u**2 + wind_v**2)
    current_speed = np.sqrt(current_u**2 + current_v**2)
    
    wind_dir = (np.degrees(np.arctan2(wind_u, wind_v)) + 180) % 360
    current_dir = (np.degrees(np.arctan2(current_u, current_v)) + 180) % 360
    
    wave_rel_angle = abs(heading - VMDR)
    wave_rel_angle = wave_rel_angle if wave_rel_angle <= 180 else 360 - wave_rel_angle
    
    wind_rel_angle = abs(heading - wind_dir)
    wind_rel_angle = wind_rel_angle if wind_rel_angle <= 180 else 360 - wind_rel_angle
    
    current_rel_angle = abs(heading - current_dir)
    current_rel_angle = current_rel_angle if current_rel_angle <= 180 else 360 - current_rel_angle
    
    wind_head_component = wind_speed * np.cos(np.radians(wind_rel_angle))
    current_head_component = current_speed * np.cos(np.radians(current_rel_angle))
    
    # Features avanzadas
    VHM0_x_wave_angle = VHM0 * np.cos(np.radians(wave_rel_angle))
    VHM0_squared = VHM0 ** 2
    wind_x_angle = wind_speed * np.cos(np.radians(wind_rel_angle))
    wind_squared = wind_speed ** 2
    wave_wind_combined = VHM0 * wind_speed
    beaufort = min(round(wind_speed / 1.5), 12)
    
    beam_draft_ratio = buque['Width'] / buque['Draft'] if buque['Draft'] > 0 else 10.0
    displacement_proxy = buque['Length'] * buque['Width'] * buque['Draft']
    
    if wave_rel_angle <= 45:
        wave_sector = 0
    elif wave_rel_angle <= 135:
        wave_sector = 1
    else:
        wave_sector = 2
    
    month = pd.Timestamp(timestamp).month
    
    current_x_angle = current_speed * np.cos(np.radians(current_rel_angle))
    
    # Construir vector de features
    feature_values = {
        'VHM0': VHM0, 'VTM10': VTM10, 'wave_rel_angle': wave_rel_angle,
        'VHM0_x_wave_angle': VHM0_x_wave_angle, 'VHM0_squared': VHM0_squared,
        'wind_speed': wind_speed, 'wind_rel_angle': wind_rel_angle,
        'wind_head_component': wind_head_component,
        'wind_x_angle': wind_x_angle, 'wind_squared': wind_squared,
        'wave_wind_combined': wave_wind_combined, 'beaufort': beaufort,
        'current_speed': current_speed, 'current_rel_angle': current_rel_angle,
        'current_head_component': current_head_component,
        'current_x_angle': current_x_angle,
        'Length': buque['Length'], 'Width': buque['Width'], 'Draft': buque['Draft'],
        'length_width_ratio': buque['Length'] / buque['Width'],
        'beam_draft_ratio': beam_draft_ratio,
        'displacement_proxy': displacement_proxy,
        'is_tanker': buque['is_tanker'],
        'wave_sector': wave_sector,
        'month': month,
    }
    
    X = pd.DataFrame([feature_values])[features_list]
    
    # Predecir SOG
    sog_pred = max(float(model.predict(X)[0]), 1.0)  # Mínimo 1 nudo
    
    # Calcular consumo
    displacement = estimar_desplazamiento(
        buque['Length'], buque['Width'], buque['Draft'], buque['is_tanker']
    )
    fc_hourly = estimar_consumo_horario(sog_pred, displacement)
    
    return sog_pred, fc_hourly, feature_values


def calcular_peso_arista(
    model, features_list,
    lat_from, lon_from, lat_to, lon_to,
    ds_waves, ds_wind, ds_currents,
    timestamp, buque, distance_nm,
    w_fuel=0.7, w_time=0.3
):
    """
    Calcula el peso (costo) de una arista del grafo.
    
    El costo es una combinación ponderada de:
    - Consumo de combustible (toneladas)
    - Tiempo de navegación (horas)
    """
    sog_pred, fc_hourly, _ = predecir_condiciones_arista(
        model, features_list,
        lat_from, lon_from, lat_to, lon_to,
        ds_waves, ds_wind, ds_currents,
        timestamp, buque
    )
    
    # Tiempo para recorrer la arista
    tiempo_horas = distance_nm / sog_pred
    
    # Consumo total en la arista
    consumo_ton = fc_hourly * tiempo_horas
    
    # CO2
    co2_ton = estimar_co2(consumo_ton)
    
    # Costo ponderado (normalizado)
    # Normalizamos: 1 ton fuel ≈ 600 USD, 1 hora ≈ variable
    costo = w_fuel * consumo_ton + w_time * tiempo_horas
    
    return {
        'costo': costo,
        'sog_pred': sog_pred,
        'fc_hourly': fc_hourly,
        'consumo_ton': consumo_ton,
        'co2_ton': co2_ton,
        'tiempo_horas': tiempo_horas,
        'distance_nm': distance_nm,
    }

# PARTE 3: OPTIMIZACIÓN DE RUTA (A*)

def heuristica_astar(nodo, destino):
    """Heurística A*: distancia en línea recta al destino."""
    return haversine_nm(nodo[0], nodo[1], destino[0], destino[1])


def encontrar_ruta_optima(
    G, origen, destino,
    model, features_list,
    ds_waves, ds_wind, ds_currents,
    timestamp_inicio, buque,
    w_fuel=0.7, w_time=0.3
):
    """
    Encuentra la ruta óptima usando A* con la función de costo
    basada en el modelo predictivo.
    """
    print(f"\n  Buscando ruta óptima...")
    print(f"    Origen:  {origen}")
    print(f"    Destino: {destino}")
    
    inicio = time.time()
    
    # A* manual para poder actualizar timestamps
    open_set = []
    heappush(open_set, (0, origen))
    
    came_from = {}
    g_score = {origen: 0}
    f_score = {origen: heuristica_astar(origen, destino)}
    
    # Metadata por arista
    edge_data = {}
    timestamps = {origen: timestamp_inicio}
    
    nodos_explorados = 0
    
    while open_set:
        current_f, current = heappop(open_set)
        nodos_explorados += 1
        
        if nodos_explorados % 100 == 0:
            dist_restante = heuristica_astar(current, destino)
            print(f"    Nodos explorados: {nodos_explorados}, dist restante: {dist_restante:.0f} nm", end='\r')
        
        if current == destino:
            elapsed = time.time() - inicio
            print(f"\n    Ruta encontrada en {elapsed:.1f}s ({nodos_explorados} nodos explorados)")
            break
        
        current_time = timestamps[current]
        
        for neighbor in G.neighbors(current):
            edge_attr = G[current][neighbor]
            distance_nm = edge_attr['distance_nm']
            
            # Calcular costo de la arista
            resultado = calcular_peso_arista(
                model, features_list,
                current[0], current[1], neighbor[0], neighbor[1],
                ds_waves, ds_wind, ds_currents,
                current_time, buque, distance_nm,
                w_fuel, w_time
            )
            
            tentative_g = g_score[current] + resultado['costo']
            
            if neighbor not in g_score or tentative_g < g_score[neighbor]:
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                f_score[neighbor] = tentative_g + heuristica_astar(neighbor, destino) * 0.01
                edge_data[(current, neighbor)] = resultado
                
                # Actualizar timestamp del vecino
                timestamps[neighbor] = pd.Timestamp(current_time) + pd.Timedelta(hours=resultado['tiempo_horas'])
                
                heappush(open_set, (f_score[neighbor], neighbor))
    
    # Reconstruir ruta
    if destino not in came_from and destino != origen:
        print(f"    ⚠ No se encontró ruta!")
        return None
    
    path = []
    current = destino
    while current in came_from:
        path.append(current)
        current = came_from[current]
    path.append(origen)
    path.reverse()
    
    # Recopilar estadísticas de la ruta
    total_distance = 0
    total_fuel = 0
    total_co2 = 0
    total_time = 0
    route_details = []
    
    for i in range(len(path) - 1):
        edge_key = (path[i], path[i+1])
        if edge_key in edge_data:
            data = edge_data[edge_key]
            total_distance += data['distance_nm']
            total_fuel += data['consumo_ton']
            total_co2 += data['co2_ton']
            total_time += data['tiempo_horas']
            route_details.append({
                'from': path[i],
                'to': path[i+1],
                **data
            })
    
    return {
        'path': path,
        'n_waypoints': len(path),
        'total_distance_nm': total_distance,
        'total_fuel_ton': total_fuel,
        'total_co2_ton': total_co2,
        'total_time_hours': total_time,
        'total_time_days': total_time / 24,
        'avg_sog': total_distance / total_time if total_time > 0 else 0,
        'details': route_details,
    }


def ruta_ortodromica(origen, destino, n_waypoints=20):
    """
    Genera waypoints a lo largo de la ruta ortodrómica (gran círculo).
    Esta es la ruta de referencia (distancia más corta sin considerar clima).
    """
    lats = np.linspace(origen[0], destino[0], n_waypoints)
    lons = np.linspace(origen[1], destino[1], n_waypoints)
    return list(zip(np.round(lats, 2), np.round(lons, 2)))

# PARTE 4: EJEMPLO DE OPTIMIZACIÓN
print(f"\n{'='*70}")
print(f"EJEMPLO DE OPTIMIZACIÓN DE RUTA")
print(f"{'='*70}")

# Ruta ejemplo: Houston (Golfo de México) → Miami
ORIGEN = (29.0, -95.0)     # Houston
DESTINO = (26.0, -80.0)    # Miami

# Buque ejemplo: carguero típico
BUQUE = {
    'Length': 200.0,
    'Width': 32.0,
    'Draft': 10.0,
    'is_tanker': 0,
}

# Timestamp de partida
TIMESTAMP_INICIO = '2024-06-15T00:00:00'

# Pesos de la función de costo
W_FUEL = 0.7   # Peso del combustible
W_TIME = 0.3   # Peso del tiempo

print(f"\nConfiguración:")
print(f"  Origen: {ORIGEN} (Houston)")
print(f"  Destino: {DESTINO} (Miami)")
print(f"  Buque: Carguero {BUQUE['Length']}m x {BUQUE['Width']}m, calado {BUQUE['Draft']}m")
print(f"  Fecha: {TIMESTAMP_INICIO}")
print(f"  Pesos: fuel={W_FUEL}, time={W_TIME}")

# Desplazamiento del buque
displacement = estimar_desplazamiento(
    BUQUE['Length'], BUQUE['Width'], BUQUE['Draft'], BUQUE['is_tanker']
)
print(f"  Desplazamiento estimado: {displacement:,.0f} toneladas")

# --- Crear grilla y grafo ---
print(f"\nCreando grilla oceánica...")
# Grilla que cubra la ruta con margen
lat_range = sorted([ORIGEN[0], DESTINO[0]])
lon_range = sorted([ORIGEN[1], DESTINO[1]])
margin = 3.0  # grados de margen

nodos, lats, lons = crear_grilla_oceanica(
    lat_range[0] - margin, lat_range[1] + margin,
    lon_range[0] - margin, lon_range[1] + margin,
    resolucion=1.0
)
print(f"  Nodos: {len(nodos):,}")

print(f"Construyendo grafo...")
G = construir_grafo(nodos, lats, lons, resolucion=1.0, max_conexion=2)
print(f"  Aristas: {G.number_of_edges():,}")

# Verificar que origen y destino están en el grafo
if ORIGEN not in G:
    # Buscar nodo más cercano
    ORIGEN = min(nodos, key=lambda n: haversine_nm(n[0], n[1], ORIGEN[0], ORIGEN[1]))
    print(f"  Origen ajustado a: {ORIGEN}")
if DESTINO not in G:
    DESTINO = min(nodos, key=lambda n: haversine_nm(n[0], n[1], DESTINO[0], DESTINO[1]))
    print(f"  Destino ajustado a: {DESTINO}")

# --- Cargar datos climáticos del mes ---
mes = 6  # Junio
print(f"\nCargando datos climáticos (mes {mes:02d})...")
ds_waves = xr.open_dataset(f'{COPERNICUS_DIR}/waves_2024_{mes:02d}.nc')
ds_wind = xr.open_dataset(f'{COPERNICUS_DIR}/wind_2024_{mes:02d}.nc')
ds_currents = xr.open_dataset(f'{COPERNICUS_DIR}/currents_2024_{mes:02d}.nc').squeeze('depth', drop=True)

# --- Encontrar ruta óptima ---
ruta_optima = encontrar_ruta_optima(
    G, ORIGEN, DESTINO,
    model, features_list,
    ds_waves, ds_wind, ds_currents,
    TIMESTAMP_INICIO, BUQUE,
    W_FUEL, W_TIME
)

# --- Calcular ruta ortodrómica como referencia ---
print(f"\nCalculando ruta ortodrómica (referencia)...")
dist_ortodromica = haversine_nm(ORIGEN[0], ORIGEN[1], DESTINO[0], DESTINO[1])
# Estimar con velocidad promedio
sog_promedio = 11.0  # nudos (promedio de la flota)
tiempo_orto = dist_ortodromica / sog_promedio
fc_orto = estimar_consumo_horario(sog_promedio, displacement) * tiempo_orto
co2_orto = estimar_co2(fc_orto)

# --- Reporte comparativo ---
print(f"COMPARACIÓN DE RUTAS")
print(f"\n{'Métrica':<30} {'Ortodrómica':>15} {'Optimizada':>15} {'Ahorro':>10}")

if ruta_optima:
    print(f"{'Distancia (nm)':<30} {dist_ortodromica:>15.1f} {ruta_optima['total_distance_nm']:>15.1f} {(1-ruta_optima['total_distance_nm']/dist_ortodromica)*100:>9.1f}%")
    print(f"{'Tiempo (horas)':<30} {tiempo_orto:>15.1f} {ruta_optima['total_time_hours']:>15.1f} {(1-ruta_optima['total_time_hours']/tiempo_orto)*100:>9.1f}%")
    print(f"{'Tiempo (días)':<30} {tiempo_orto/24:>15.2f} {ruta_optima['total_time_days']:>15.2f}")
    print(f"{'Combustible (ton)':<30} {fc_orto:>15.2f} {ruta_optima['total_fuel_ton']:>15.2f} {(1-ruta_optima['total_fuel_ton']/fc_orto)*100:>9.1f}%")
    print(f"{'CO2 (ton)':<30} {co2_orto:>15.2f} {ruta_optima['total_co2_ton']:>15.2f} {(1-ruta_optima['total_co2_ton']/co2_orto)*100:>9.1f}%")
    print(f"{'Velocidad promedio (nudos)':<30} {sog_promedio:>15.1f} {ruta_optima['avg_sog']:>15.1f}")
    print(f"{'Waypoints':<30} {'N/A':>15} {ruta_optima['n_waypoints']:>15}")
    
    # Guardar ruta
    route_df = pd.DataFrame(ruta_optima['details'])
    route_df.to_csv(f'{OUTPUT_DIR}/routing/ruta_ejemplo.csv', index=False)
    
    # Guardar waypoints
    waypoints_df = pd.DataFrame(ruta_optima['path'], columns=['lat', 'lon'])
    waypoints_df.to_csv(f'{OUTPUT_DIR}/routing/waypoints_ejemplo.csv', index=False)
    
    print(f"\nWaypoints de la ruta óptima:")
    for i, wp in enumerate(ruta_optima['path']):
        print(f"  {i+1:3d}. ({wp[0]:6.2f}, {wp[1]:7.2f})")
    
    print(f"\nArchivos guardados:")
    print(f"  {OUTPUT_DIR}/routing/ruta_ejemplo.csv")
    print(f"  {OUTPUT_DIR}/routing/waypoints_ejemplo.csv")
else:
    print(f"  No se encontró ruta óptima.")

# Cerrar datasets
ds_waves.close()
ds_wind.close()
ds_currents.close()

print(f"FASE 3 COMPLETADA")