"""
VALIDACIÓN CONTRA RUTAS REALES
===============================
Compara las rutas optimizadas por el modelo vs los viajes reales
que los buques hicieron en 2024 entre los mismos pares de puertos.

Lógica:
1. Seleccionar viajes reales cuyo origen y destino estén cerca de puertos conocidos
2. Para cada viaje real, estimar su consumo usando el modelo ML (mismas condiciones)
3. Optimizar la misma ruta con A* + filtro de tierra
4. Comparar: distancia, tiempo, consumo estimado, CO2

Esto da credibilidad al ahorro porque compara contra lo que realmente hicieron
los buques, no contra la ortodrómica teórica.
"""

import pandas as pd
import numpy as np
import xarray as xr
import joblib
import pickle
import time
import gc
from heapq import heappush, heappop
import warnings
warnings.filterwarnings('ignore')

# CONFIGURACIÓN

# Puertos de referencia (lat, lon, nombre)
PUERTOS = {
    'Houston':       (29.0, -95.0),
    'Miami':         (26.0, -80.0),
    'Nueva Orleans': (30.0, -90.0),
    'Jacksonville':  (30.0, -81.0),
    'Norfolk':       (37.0, -76.0),
    'Nueva York':    (40.0, -74.0),
    'Tampa':         (28.0, -83.0),
    'Corpus Christi': (28.0, -97.0),
}

# Radio de proximidad para asociar un viaje a un puerto (grados)
RADIO_PUERTO = 1.5  # ~90 nm

# Pares de puertos a analizar (los más transitados en el dataset)
PARES_ANALISIS = [
    ('Houston', 'Miami'),
    ('Houston', 'Tampa'),
    ('Houston', 'Jacksonville'),
    ('Nueva Orleans', 'Miami'),
    ('Norfolk', 'Jacksonville'),
    ('Houston', 'Nueva York'),
    ('Nueva Orleans', 'Tampa'),
    ('Corpus Christi', 'Houston'),
]

# Número máximo de viajes a analizar por par de puertos
MAX_VIAJES_POR_PAR = 10

# FUNCIONES AUXILIARES

def haversine_nm(lat1, lon1, lat2, lon2):
    R = 3440.065
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2-lat1)/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin((lon2-lon1)/2)**2
    return R * 2 * np.arcsin(np.sqrt(a))

def bearing(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlon = lon2 - lon1
    return (np.degrees(np.arctan2(np.sin(dlon)*np.cos(lat2),
            np.cos(lat1)*np.sin(lat2)-np.sin(lat1)*np.cos(lat2)*np.cos(dlon)))+360)%360

def estimar_desplazamiento(L, W, D, is_t):
    return (0.75 if is_t else 0.65)*L*W*D*1.025

def estimar_consumo_horario(sog, disp, c=500):
    return 0.000185*(disp**(2/3))*(sog**3)/c

def estimar_co2(consumo):
    return consumo * 3.114

def puerto_mas_cercano(lat, lon, puertos):
    """Retorna el nombre del puerto más cercano y la distancia."""
    mejor = None
    mejor_dist = float('inf')
    for nombre, (plat, plon) in puertos.items():
        d = haversine_nm(lat, lon, plat, plon)
        if d < mejor_dist:
            mejor_dist = d
            mejor = nombre
    return mejor, mejor_dist


def predecir_velocidad(model, fl, heading, lat, lon, ts, dw, dwi, dc, buque):
    try:
        w = dw.interp(latitude=lat, longitude=lon, time=ts, method='linear')
        VHM0, VTM10, VMDR = float(w['VHM0'].values), float(w['VTM10'].values), float(w['VMDR'].values)
    except: VHM0, VTM10, VMDR = 1.0, 6.0, 180.0
    try:
        wi = dwi.interp(latitude=lat, longitude=lon, time=ts, method='linear')
        wu, wv = float(wi['eastward_wind'].values), float(wi['northward_wind'].values)
    except: wu, wv = 0.0, 0.0
    try:
        cu = dc.interp(latitude=lat, longitude=lon, time=ts, method='linear')
        cru, crv = float(cu['uo'].values), float(cu['vo'].values)
    except: cru, crv = 0.0, 0.0

    ws = np.sqrt(wu**2+wv**2); cs = np.sqrt(cru**2+crv**2)
    wd = (np.degrees(np.arctan2(wu, wv))+180)%360
    cd = (np.degrees(np.arctan2(cru, crv))+180)%360
    ra = lambda h,d: (lambda x: x if x<=180 else 360-x)(abs(h-d))
    wr, windr, cr = ra(heading, VMDR), ra(heading, wd), ra(heading, cd)
    bdr = buque['Width']/buque['Draft'] if buque['Draft']>0 else 10.0

    f = {'VHM0':VHM0,'VTM10':VTM10,'wave_rel_angle':wr,
         'VHM0_x_wave_angle':VHM0*np.cos(np.radians(wr)),'VHM0_squared':VHM0**2,
         'wind_speed':ws,'wind_rel_angle':windr,
         'wind_head_component':ws*np.cos(np.radians(windr)),
         'wind_x_angle':ws*np.cos(np.radians(windr)),'wind_squared':ws**2,
         'wave_wind_combined':VHM0*ws,'beaufort':min(round(ws/1.5),12),
         'current_speed':cs,'current_rel_angle':cr,
         'current_head_component':cs*np.cos(np.radians(cr)),
         'current_x_angle':cs*np.cos(np.radians(cr)),
         'Length':buque['Length'],'Width':buque['Width'],'Draft':buque['Draft'],
         'length_width_ratio':buque['Length']/buque['Width'],'beam_draft_ratio':bdr,
         'displacement_proxy':buque['Length']*buque['Width']*buque['Draft'],
         'is_tanker':buque['is_tanker'],
         'wave_sector':0 if wr<=45 else(1 if wr<=135 else 2),
         'month':pd.Timestamp(ts).month}
    X = pd.DataFrame([f])[fl]
    return max(float(model.predict(X)[0]), 1.0)


def optimizar_ruta(model, fl, origen, destino, buque, timestamp,
                   dw, dwi, dc, sea_mask=None, resolucion=1.0, w_fuel=0.7, w_time=0.3):
    """Optimización A* con filtro de tierra."""
    margin = 3.0
    lr = sorted([origen[0], destino[0]]); lo = sorted([origen[1], destino[1]])
    lats = np.arange(lr[0]-margin, lr[1]+margin+resolucion, resolucion)
    lons = np.arange(lo[0]-margin, lo[1]+margin+resolucion, resolucion)

    ns = set()
    for la in lats:
        for ln in lons:
            nodo = (round(la, 2), round(ln, 2))
            if sea_mask is not None:
                if sea_mask.get(nodo, False):
                    ns.add(nodo)
            else:
                ns.add(nodo)

    if not ns:
        return None

    oa = min(ns, key=lambda n: haversine_nm(n[0], n[1], origen[0], origen[1]))
    da = min(ns, key=lambda n: haversine_nm(n[0], n[1], destino[0], destino[1]))
    disp = estimar_desplazamiento(buque['Length'], buque['Width'], buque['Draft'], buque['is_tanker'])

    ops = [(0, oa)]; cf = {}; gs = {oa: 0}; tsm = {oa: pd.Timestamp(timestamp)}; ed = {}
    offs = [(di*resolucion, dj*resolucion) for di in range(-2,3) for dj in range(-2,3) if not(di==0 and dj==0)]
    exp = 0

    while ops:
        _, cur = heappop(ops); exp += 1
        if cur == da: break
        if exp > 3000: break
        ct = tsm[cur]
        for dl, dn in offs:
            nb = (round(cur[0]+dl, 2), round(cur[1]+dn, 2))
            if nb not in ns: continue
            d = haversine_nm(cur[0], cur[1], nb[0], nb[1])
            h = bearing(cur[0], cur[1], nb[0], nb[1])
            sp = predecir_velocidad(model, fl, h, (cur[0]+nb[0])/2, (cur[1]+nb[1])/2, ct, dw, dwi, dc, buque)
            th = d/sp; co = estimar_consumo_horario(sp, disp)*th
            tent = gs[cur] + w_fuel*co + w_time*th
            if nb not in gs or tent < gs[nb]:
                cf[nb] = cur; gs[nb] = tent; tsm[nb] = ct+pd.Timedelta(hours=th)
                ed[(cur, nb)] = {'sog':sp, 'consumo':co, 'tiempo':th, 'dist':d}
                heappush(ops, (tent + haversine_nm(nb[0], nb[1], da[0], da[1])*0.01, nb))

    if da not in cf and da != oa:
        return None

    path = []; n = da
    while n in cf: path.append(n); n = cf[n]
    path.append(oa); path.reverse()

    td = tf = tt = 0
    for i in range(len(path)-1):
        k = (path[i], path[i+1])
        if k in ed:
            dd = ed[k]; td += dd['dist']; tf += dd['consumo']; tt += dd['tiempo']

    return {'path': path, 'total_distance_nm': td, 'total_fuel_ton': tf,
            'total_co2_ton': estimar_co2(tf), 'total_time_hours': tt,
            'avg_sog': td/tt if tt>0 else 0}


def estimar_consumo_viaje_real(pings_df, buque, model, fl, dw, dwi, dc):
    """
    Estima el consumo de un viaje real ping a ping.
    Para cada par de pings consecutivos:
    - Calcula distancia y tiempo real (de AIS)
    - Usa SOG real del AIS (no la predicción del modelo)
    - Estima consumo con fórmula de Admiralty usando el SOG real
    """
    disp = estimar_desplazamiento(buque['Length'], buque['Width'], buque['Draft'], buque['is_tanker'])
    
    pings = pings_df.sort_values('BaseDateTime').reset_index(drop=True)
    
    total_dist = 0
    total_fuel = 0
    total_time = 0
    
    for i in range(len(pings)-1):
        p1 = pings.iloc[i]
        p2 = pings.iloc[i+1]
        
        # Distancia real entre pings
        dist = haversine_nm(p1['LAT'], p1['LON'], p2['LAT'], p2['LON'])
        
        # Tiempo real entre pings
        dt = (p2['BaseDateTime'] - p1['BaseDateTime']).total_seconds() / 3600
        if dt <= 0:
            continue
        
        # SOG real del AIS (promedio de los dos pings)
        sog_real = (p1['SOG'] + p2['SOG']) / 2
        if sog_real < 0.5:
            continue  # Ignorar segmentos donde el buque está parado
        
        # Consumo estimado usando SOG real y fórmula de Admiralty
        consumo_seg = estimar_consumo_horario(sog_real, disp) * dt
        
        total_dist += dist
        total_fuel += consumo_seg
        total_time += dt
    
    return {
        'dist_real_nm': total_dist,
        'fuel_real_ton': total_fuel,
        'co2_real_ton': estimar_co2(total_fuel),
        'time_real_hours': total_time,
        'avg_sog_real': total_dist / total_time if total_time > 0 else 0,
    }


# PASO 1: CARGAR RECURSOS
print(f"VALIDACIÓN CONTRA RUTAS REALES")

# Modelo
model, fl = joblib.load('models/best_model_v2.pkl'), pd.read_csv('models/features_v2.csv', header=None)[0].tolist()
print(f"Modelo cargado: {len(fl)} features")

# Máscara de tierra
mask_path = 'data/routing/sea_mask.pkl'
sea_mask = None
if os.path.exists(mask_path):
    with open(mask_path, 'rb') as f:
        sea_mask = pickle.load(f)
    print(f"Máscara cargada: {sum(1 for v in sea_mask.values() if v)} nodos de mar")
else:
    print("⚠️ Máscara no encontrada, se usará sin filtro de tierra")

# Ships
import os
ships = pd.read_parquet('data/ships_clean.parquet')
ships_dict = ships.set_index('MMSI').to_dict('index')
print(f"Ships cargados: {len(ships_dict):,}")

# Trip stats
trip_stats = pd.read_parquet('clean_data/trip_stats_region.parquet')
print(f"Trip stats cargados: {len(trip_stats):,} viajes")

# PASO 2: ASOCIAR VIAJES A PARES DE PUERTOS
print(f"ASOCIACIÓN DE VIAJES A PARES DE PUERTOS")

# Para cada viaje, encontrar puerto de origen y destino más cercano
trip_stats['puerto_origen'] = ''
trip_stats['puerto_destino'] = ''
trip_stats['dist_origen_nm'] = 0.0
trip_stats['dist_destino_nm'] = 0.0

for idx, row in trip_stats.iterrows():
    po, do_dist = puerto_mas_cercano(row['lat_inicio'], row['lon_inicio'], PUERTOS)
    pd_name, dd_dist = puerto_mas_cercano(row['lat_fin'], row['lon_fin'], PUERTOS)
    trip_stats.at[idx, 'puerto_origen'] = po
    trip_stats.at[idx, 'puerto_destino'] = pd_name
    trip_stats.at[idx, 'dist_origen_nm'] = do_dist
    trip_stats.at[idx, 'dist_destino_nm'] = dd_dist

# Filtrar viajes que están cerca de los puertos
RADIO_NM = RADIO_PUERTO * 60  # convertir grados a nm aprox
viajes_cerca = trip_stats[
    (trip_stats['dist_origen_nm'] < RADIO_NM) &
    (trip_stats['dist_destino_nm'] < RADIO_NM)
]

print(f"Viajes cerca de puertos conocidos: {len(viajes_cerca):,} de {len(trip_stats):,}")

# PASO 3: SELECCIONAR VIAJES CANDIDATOS POR PAR
print(f"SELECCIÓN DE VIAJES POR PAR DE PUERTOS")

viajes_seleccionados = []

for orig, dest in PARES_ANALISIS:
    candidatos = viajes_cerca[
        (viajes_cerca['puerto_origen'] == orig) &
        (viajes_cerca['puerto_destino'] == dest) &
        (viajes_cerca['duracion_horas'] >= 24) &
        (viajes_cerca['sog_mean'] >= 5) &
        (viajes_cerca['sog_mean'] <= 15)
    ].copy()
    
    n = min(len(candidatos), MAX_VIAJES_POR_PAR)
    if n > 0:
        # Seleccionar los viajes más "típicos" (cerca de la mediana de duración)
        mediana_dur = candidatos['duracion_horas'].median()
        candidatos['dist_mediana'] = abs(candidatos['duracion_horas'] - mediana_dur)
        seleccion = candidatos.nsmallest(n, 'dist_mediana')
        viajes_seleccionados.append(seleccion)
        print(f"  {orig:20s} → {dest:20s}: {n:3d} viajes seleccionados (de {len(candidatos)})")
    else:
        print(f"  {orig:20s} → {dest:20s}:   0 viajes (sin candidatos)")

if not viajes_seleccionados:
    print("\n❌ No se encontraron viajes para analizar.")
    exit()

df_seleccion = pd.concat(viajes_seleccionados, ignore_index=True)
print(f"\nTotal viajes seleccionados: {len(df_seleccion)}")

# PASO 4: COMPARACIÓN VIAJE A VIAJE
print(f"COMPARACIÓN: RUTA REAL vs RUTA OPTIMIZADA")

resultados_comparacion = []
cache_clima = {}  # Cache de datasets climáticos por mes

for idx, viaje in df_seleccion.iterrows():
    trip_id = viaje['trip_id']
    mmsi = viaje['mmsi']
    orig_name = viaje['puerto_origen']
    dest_name = viaje['puerto_destino']
    mes = viaje['inicio'].month if hasattr(viaje['inicio'], 'month') else pd.Timestamp(viaje['inicio']).month
    
    print(f"\n  [{idx+1}/{len(df_seleccion)}] Trip {trip_id}: {orig_name} → {dest_name} (mes {mes})")
    
    # Obtener datos del buque
    if mmsi not in ships_dict:
        print(f"    ⚠️ MMSI {mmsi} no encontrado en ships, skip")
        continue
    
    ship_info = ships_dict[mmsi]
    buque = {
        'Length': float(ship_info.get('Length', 200)),
        'Width': float(ship_info.get('Width', 32)),
        'Draft': float(ship_info.get('Draft', 10)),
        'is_tanker': 1 if ship_info.get('VesselType', 70) >= 80 else 0
    }
    
    if buque['Length'] <= 0 or buque['Width'] <= 0 or buque['Draft'] <= 0:
        print(f"    ⚠️ Dimensiones inválidas, skip")
        continue
    
    # Cargar datos climáticos (con cache)
    if mes not in cache_clima:
        print(f"    Cargando clima mes {mes}...")
        dw = xr.open_dataset(f'data/copernicus/waves_2024_{mes:02d}.nc')
        dwi = xr.open_dataset(f'data/copernicus/wind_2024_{mes:02d}.nc')
        dc = xr.open_dataset(f'data/copernicus/currents_2024_{mes:02d}.nc').squeeze('depth', drop=True)
        cache_clima[mes] = (dw, dwi, dc)
    dw, dwi, dc = cache_clima[mes]
    
    # --- RUTA REAL: cargar pings y estimar consumo ---
    pings = None
    for m in range(1, 13):
        ruta_archivo = f'clean_data/logs_region_{m:02d}.parquet'
        if not os.path.exists(ruta_archivo):
            ruta_archivo = f'data/logs_region_{m:02d}.parquet'
        if not os.path.exists(ruta_archivo):
            continue
        df_mes = pd.read_parquet(ruta_archivo, columns=['MMSI', 'LAT', 'LON', 'SOG', 'COG', 'Heading', 'BaseDateTime', 'trip_id'])
        df_trip = df_mes[df_mes['trip_id'] == trip_id]
        if len(df_trip) > 0:
            pings = df_trip.copy()
            del df_mes
            break
        del df_mes
    
    if pings is None or len(pings) < 10:
        print(f"    ⚠️ No se encontraron pings suficientes para trip {trip_id}, skip")
        continue
    
    pings['BaseDateTime'] = pd.to_datetime(pings['BaseDateTime'])
    
    print(f"    Pings reales: {len(pings)}")
    
    # Estimar consumo del viaje real
    real = estimar_consumo_viaje_real(pings, buque, model, fl, dw, dwi, dc)
    print(f"    Real: {real['dist_real_nm']:.0f} nm, {real['time_real_hours']:.1f}h, "
          f"{real['fuel_real_ton']:.2f} ton fuel, SOG {real['avg_sog_real']:.1f} kn")
    
    # --- RUTA OPTIMIZADA ---
    origen_coords = PUERTOS[orig_name]
    destino_coords = PUERTOS[dest_name]
    timestamp = str(viaje['inicio'])
    
    inicio_opt = time.time()
    opt = optimizar_ruta(model, fl, origen_coords, destino_coords, buque, timestamp,
                         dw, dwi, dc, sea_mask, 1.0, 0.7, 0.3)
    tiempo_opt = time.time() - inicio_opt
    
    if opt is None:
        print(f"    ⚠️ No se encontró ruta optimizada, skip")
        continue
    
    print(f"    Optim: {opt['total_distance_nm']:.0f} nm, {opt['total_time_hours']:.1f}h, "
          f"{opt['total_fuel_ton']:.2f} ton fuel, SOG {opt['avg_sog']:.1f} kn ({tiempo_opt:.0f}s)")
    
    # --- RUTA ORTODRÓMICA (referencia) ---
    dist_orto = haversine_nm(origen_coords[0], origen_coords[1], destino_coords[0], destino_coords[1])
    sog_ref = real['avg_sog_real']  # Usar el SOG real como referencia
    disp = estimar_desplazamiento(buque['Length'], buque['Width'], buque['Draft'], buque['is_tanker'])
    tiempo_orto = dist_orto / sog_ref if sog_ref > 0 else 0
    fuel_orto = estimar_consumo_horario(sog_ref, disp) * tiempo_orto
    
    # --- CALCULAR AHORROS ---
    ahorro_fuel_vs_real = (1 - opt['total_fuel_ton'] / real['fuel_real_ton']) * 100 if real['fuel_real_ton'] > 0 else 0
    ahorro_co2_vs_real = (1 - opt['total_co2_ton'] / real['co2_real_ton']) * 100 if real['co2_real_ton'] > 0 else 0
    
    resultado = {
        'trip_id': trip_id,
        'mmsi': mmsi,
        'origen': orig_name,
        'destino': dest_name,
        'mes': mes,
        'eslora': buque['Length'],
        'is_tanker': buque['is_tanker'],
        # Real
        'real_dist_nm': real['dist_real_nm'],
        'real_time_h': real['time_real_hours'],
        'real_fuel_ton': real['fuel_real_ton'],
        'real_co2_ton': real['co2_real_ton'],
        'real_sog': real['avg_sog_real'],
        'real_pings': len(pings),
        # Optimizada
        'opt_dist_nm': opt['total_distance_nm'],
        'opt_time_h': opt['total_time_hours'],
        'opt_fuel_ton': opt['total_fuel_ton'],
        'opt_co2_ton': opt['total_co2_ton'],
        'opt_sog': opt['avg_sog'],
        'opt_waypoints': len(opt['path']),
        # Ortodrómica
        'orto_dist_nm': dist_orto,
        'orto_time_h': tiempo_orto,
        'orto_fuel_ton': fuel_orto,
        # Ahorros
        'ahorro_fuel_vs_real_pct': ahorro_fuel_vs_real,
        'ahorro_co2_vs_real_pct': ahorro_co2_vs_real,
        'ahorro_fuel_usd': (real['fuel_real_ton'] - opt['total_fuel_ton']) * 600,
    }
    
    resultados_comparacion.append(resultado)
    
    print(f"    → Ahorro vs real: {ahorro_fuel_vs_real:+.1f}% fuel, ${resultado['ahorro_fuel_usd']:+,.0f} USD")
    
    del pings
    gc.collect()

# Cerrar datasets climáticos
for dw, dwi, dc in cache_clima.values():
    dw.close(); dwi.close(); dc.close()

# PASO 5: ANÁLISIS DE RESULTADOS
if not resultados_comparacion:
    print("\n❌ No se generaron resultados de comparación.")
    exit()

df_comp = pd.DataFrame(resultados_comparacion)
df_comp.to_parquet('data/routing/validation_results.parquet', index=False)
df_comp.to_csv('data/routing/validation_results.csv', index=False)

print(f"RESULTADOS DE VALIDACIÓN")
print(f"Viajes analizados: {len(df_comp)}")
print(f"Pares de puertos: {df_comp.groupby(['origen','destino']).size().reset_index(name='n').shape[0]}")

# Resumen global
print(f"\n--- RESUMEN GLOBAL ---")
print(f"  Ahorro medio de combustible vs rutas reales:  {df_comp['ahorro_fuel_vs_real_pct'].mean():+.1f}%")
print(f"  Ahorro mediana de combustible vs rutas reales: {df_comp['ahorro_fuel_vs_real_pct'].median():+.1f}%")
print(f"  Ahorro medio de CO2 vs rutas reales:           {df_comp['ahorro_co2_vs_real_pct'].mean():+.1f}%")
print(f"  Ahorro medio en USD (@$600/ton):               ${df_comp['ahorro_fuel_usd'].mean():+,.0f}")
print(f"  Ahorro total en USD:                           ${df_comp['ahorro_fuel_usd'].sum():+,.0f}")

# Resumen por par de puertos
print(f"\n--- AHORRO POR PAR DE PUERTOS ---")
resumen_par = df_comp.groupby(['origen', 'destino']).agg(
    n_viajes=('trip_id', 'count'),
    ahorro_fuel_mean=('ahorro_fuel_vs_real_pct', 'mean'),
    ahorro_fuel_median=('ahorro_fuel_vs_real_pct', 'median'),
    ahorro_usd_mean=('ahorro_fuel_usd', 'mean'),
    dist_real_mean=('real_dist_nm', 'mean'),
    dist_opt_mean=('opt_dist_nm', 'mean'),
    sog_real_mean=('real_sog', 'mean'),
    sog_opt_mean=('opt_sog', 'mean'),
).reset_index()

for _, row in resumen_par.iterrows():
    print(f"\n  {row['origen']} → {row['destino']} ({row['n_viajes']} viajes)")
    print(f"    Dist:  real {row['dist_real_mean']:.0f} nm → opt {row['dist_opt_mean']:.0f} nm")
    print(f"    SOG:   real {row['sog_real_mean']:.1f} kn → opt {row['sog_opt_mean']:.1f} kn")
    print(f"    Ahorro fuel: {row['ahorro_fuel_mean']:+.1f}% (mediana {row['ahorro_fuel_median']:+.1f}%)")
    print(f"    Ahorro USD:  ${row['ahorro_usd_mean']:+,.0f} por viaje")

# Distribución de ahorros
print(f"\n--- DISTRIBUCIÓN DE AHORROS ---")
print(f"  Viajes con ahorro > 0%:     {(df_comp['ahorro_fuel_vs_real_pct'] > 0).sum()} ({(df_comp['ahorro_fuel_vs_real_pct'] > 0).mean()*100:.0f}%)")
print(f"  Viajes con ahorro > 10%:    {(df_comp['ahorro_fuel_vs_real_pct'] > 10).sum()} ({(df_comp['ahorro_fuel_vs_real_pct'] > 10).mean()*100:.0f}%)")
print(f"  Viajes con ahorro > 20%:    {(df_comp['ahorro_fuel_vs_real_pct'] > 20).sum()} ({(df_comp['ahorro_fuel_vs_real_pct'] > 20).mean()*100:.0f}%)")
print(f"  Viajes con mayor consumo:   {(df_comp['ahorro_fuel_vs_real_pct'] < 0).sum()} ({(df_comp['ahorro_fuel_vs_real_pct'] < 0).mean()*100:.0f}%)")

print(f"\n  Ahorro mínimo:  {df_comp['ahorro_fuel_vs_real_pct'].min():+.1f}%")
print(f"  Percentil 25:   {df_comp['ahorro_fuel_vs_real_pct'].quantile(0.25):+.1f}%")
print(f"  Mediana:         {df_comp['ahorro_fuel_vs_real_pct'].median():+.1f}%")
print(f"  Percentil 75:   {df_comp['ahorro_fuel_vs_real_pct'].quantile(0.75):+.1f}%")
print(f"  Ahorro máximo:  {df_comp['ahorro_fuel_vs_real_pct'].max():+.1f}%")

# Tabla detallada
print(f"\n--- DETALLE POR VIAJE ---")
cols_show = ['origen', 'destino', 'mes', 'real_dist_nm', 'real_fuel_ton', 'opt_dist_nm', 'opt_fuel_ton', 'ahorro_fuel_vs_real_pct', 'ahorro_fuel_usd']
print(df_comp[cols_show].to_string(index=False, float_format='%.1f'))

print(f"VALIDACIÓN COMPLETA")
print(f"  Resultados guardados en: data/routing/validation_results.parquet")
print(f"  CSV para presentación:   data/routing/validation_results.csv")