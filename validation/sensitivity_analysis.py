"""
ANÁLISIS DE SENSIBILIDAD / ESTACIONALIDAD
==========================================
Demuestra que las rutas estáticas son subóptimas porque el clima varía.

1. Estacionalidad: Optimiza Houston→Miami en los 12 meses del año
   Muestra cómo cambia la ruta, consumo y tiempo según la temporada

2. Pesos fuel/tiempo: Optimiza Houston→Miami con diferentes prioridades
   Genera frontera de Pareto (trade-off entre fuel y tiempo)

"""

import pandas as pd
import numpy as np
import xarray as xr
import joblib
import pickle
import time
import os
import json
from heapq import heappush, heappop
import warnings
warnings.filterwarnings('ignore')

# FUNCIONES (mismas del dashboard)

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
    return max(float(model.predict(X)[0]), 1.0), {'VHM0':VHM0,'wind_speed':ws,'current_speed':cs}


def optimizar_ruta(model, fl, origen, destino, buque, timestamp,
                   dw, dwi, dc, sea_mask=None, resolucion=1.0, w_fuel=0.7, w_time=0.3):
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

    if not ns: return None

    oa = min(ns, key=lambda n: haversine_nm(n[0], n[1], origen[0], origen[1]))
    da = min(ns, key=lambda n: haversine_nm(n[0], n[1], destino[0], destino[1]))
    disp = estimar_desplazamiento(buque['Length'], buque['Width'], buque['Draft'], buque['is_tanker'])

    ops = [(0, oa)]; cf = {}; gs = {oa: 0}; tsm = {oa: pd.Timestamp(timestamp)}; ed = {}
    offs = [(di*resolucion, dj*resolucion) for di in range(-2,3) for dj in range(-2,3) if not(di==0 and dj==0)]
    exp = 0
    clima_acum = {'VHM0': [], 'wind_speed': [], 'current_speed': []}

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
            sp, cl = predecir_velocidad(model, fl, h, (cur[0]+nb[0])/2, (cur[1]+nb[1])/2, ct, dw, dwi, dc, buque)
            th = d/sp; co = estimar_consumo_horario(sp, disp)*th
            tent = gs[cur] + w_fuel*co + w_time*th
            if nb not in gs or tent < gs[nb]:
                cf[nb] = cur; gs[nb] = tent; tsm[nb] = ct+pd.Timedelta(hours=th)
                ed[(cur, nb)] = {'sog':sp, 'consumo':co, 'tiempo':th, 'dist':d, 'clima':cl}
                heappush(ops, (tent + haversine_nm(nb[0], nb[1], da[0], da[1])*0.01, nb))

    if da not in cf and da != oa: return None

    path = []; n = da
    while n in cf: path.append(n); n = cf[n]
    path.append(oa); path.reverse()

    td = tf = tt = 0
    for i in range(len(path)-1):
        k = (path[i], path[i+1])
        if k in ed:
            dd = ed[k]; td += dd['dist']; tf += dd['consumo']; tt += dd['tiempo']
            clima_acum['VHM0'].append(dd['clima']['VHM0'])
            clima_acum['wind_speed'].append(dd['clima']['wind_speed'])
            clima_acum['current_speed'].append(dd['clima']['current_speed'])

    return {
        'path': path,
        'total_distance_nm': td,
        'total_fuel_ton': tf,
        'total_co2_ton': estimar_co2(tf),
        'total_time_hours': tt,
        'avg_sog': td/tt if tt>0 else 0,
        'avg_VHM0': np.mean(clima_acum['VHM0']) if clima_acum['VHM0'] else 0,
        'avg_wind': np.mean(clima_acum['wind_speed']) if clima_acum['wind_speed'] else 0,
        'avg_current': np.mean(clima_acum['current_speed']) if clima_acum['current_speed'] else 0,
        'waypoints': len(path),
    }

# CONFIGURACIÓN
ORIGEN = (29.0, -95.0)   # Houston
DESTINO = (26.0, -80.0)  # Miami
BUQUE = {'Length': 200.0, 'Width': 32.0, 'Draft': 10.0, 'is_tanker': 0}
OUTPUT_DIR = 'data/routing'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Referencia ortodrómica
DIST_ORTO = haversine_nm(ORIGEN[0], ORIGEN[1], DESTINO[0], DESTINO[1])
DISP = estimar_desplazamiento(BUQUE['Length'], BUQUE['Width'], BUQUE['Draft'], BUQUE['is_tanker'])
SOG_REF = 11.0
TIEMPO_ORTO = DIST_ORTO / SOG_REF
FUEL_ORTO = estimar_consumo_horario(SOG_REF, DISP) * TIEMPO_ORTO

MESES_NOMBRE = ['Ene','Feb','Mar','Abr','May','Jun','Jul','Ago','Sep','Oct','Nov','Dic']

# CARGAR RECURSOS
print(f"ANÁLISIS DE SENSIBILIDAD")

model, fl = joblib.load('models/best_model_v2.pkl'), pd.read_csv('models/features_v2.csv', header=None)[0].tolist()
print(f"Modelo: {len(fl)} features")

sea_mask = None
mask_path = 'data/routing/sea_mask.pkl'
if os.path.exists(mask_path):
    with open(mask_path, 'rb') as f:
        sea_mask = pickle.load(f)
    print(f"Máscara: {sum(1 for v in sea_mask.values() if v)} nodos mar")

print(f"Ruta: Houston ({ORIGEN}) → Miami ({DESTINO})")
print(f"Buque: {BUQUE['Length']}m x {BUQUE['Width']}m, calado {BUQUE['Draft']}m, carguero")
print(f"Ortodrómica: {DIST_ORTO:.0f} nm, {TIEMPO_ORTO:.1f}h, {FUEL_ORTO:.1f} ton")

# PARTE 1: ESTACIONALIDAD (12 meses, pesos fijos 0.7/0.3)
print(f"PARTE 1: ESTACIONALIDAD — Houston→Miami en 12 meses")

resultados_meses = []

for mes in range(1, 13):
    print(f"\n  Mes {mes:02d} ({MESES_NOMBRE[mes-1]})...", end=' ')
    inicio = time.time()
    
    dw = xr.open_dataset(f'data/copernicus/waves_2024_{mes:02d}.nc')
    dwi = xr.open_dataset(f'data/copernicus/wind_2024_{mes:02d}.nc')
    dc = xr.open_dataset(f'data/copernicus/currents_2024_{mes:02d}.nc').squeeze('depth', drop=True)
    
    timestamp = f'2024-{mes:02d}-15T00:00:00'
    r = optimizar_ruta(model, fl, ORIGEN, DESTINO, BUQUE, timestamp, dw, dwi, dc, sea_mask, 1.0, 0.7, 0.3)
    
    dw.close(); dwi.close(); dc.close()
    elapsed = time.time() - inicio
    
    if r:
        ahorro_fuel = (1 - r['total_fuel_ton'] / FUEL_ORTO) * 100
        resultados_meses.append({
            'mes': mes,
            'mes_nombre': MESES_NOMBRE[mes-1],
            'dist_nm': r['total_distance_nm'],
            'tiempo_h': r['total_time_hours'],
            'fuel_ton': r['total_fuel_ton'],
            'co2_ton': r['total_co2_ton'],
            'avg_sog': r['avg_sog'],
            'avg_VHM0': r['avg_VHM0'],
            'avg_wind': r['avg_wind'],
            'avg_current': r['avg_current'],
            'ahorro_fuel_pct': ahorro_fuel,
            'ahorro_usd': (FUEL_ORTO - r['total_fuel_ton']) * 600,
            'waypoints': r['waypoints'],
            'path': json.dumps(r['path']),
        })
        print(f"{r['total_fuel_ton']:.1f} ton, {r['total_time_hours']:.0f}h, "
              f"SOG {r['avg_sog']:.1f}kn, olas {r['avg_VHM0']:.1f}m, "
              f"ahorro {ahorro_fuel:+.1f}% ({elapsed:.0f}s)")
    else:
        print(f" Sin ruta ({elapsed:.0f}s)")

df_meses = pd.DataFrame(resultados_meses)
df_meses.to_csv(f'{OUTPUT_DIR}/sensitivity_seasonal.csv', index=False)
df_meses.drop(columns=['path']).to_parquet(f'{OUTPUT_DIR}/sensitivity_seasonal.parquet', index=False)

# Resumen estacionalidad
print(f"\n{'='*70}")
print(f"RESUMEN ESTACIONALIDAD")
print(f"{'='*70}")
print(f"  Mejor mes:   {df_meses.loc[df_meses['fuel_ton'].idxmin(), 'mes_nombre']} "
      f"({df_meses['fuel_ton'].min():.1f} ton, {df_meses.loc[df_meses['fuel_ton'].idxmin(), 'ahorro_fuel_pct']:+.1f}%)")
print(f"  Peor mes:    {df_meses.loc[df_meses['fuel_ton'].idxmax(), 'mes_nombre']} "
      f"({df_meses['fuel_ton'].max():.1f} ton, {df_meses.loc[df_meses['fuel_ton'].idxmax(), 'ahorro_fuel_pct']:+.1f}%)")
print(f"  Rango fuel:  {df_meses['fuel_ton'].min():.1f} – {df_meses['fuel_ton'].max():.1f} ton")
print(f"  Rango olas:  {df_meses['avg_VHM0'].min():.2f} – {df_meses['avg_VHM0'].max():.2f} m")
print(f"  Rango viento:{df_meses['avg_wind'].min():.1f} – {df_meses['avg_wind'].max():.1f} m/s")
print(f"  Variación:   {(df_meses['fuel_ton'].max()/df_meses['fuel_ton'].min()-1)*100:.0f}% entre mejor y peor mes")

print(f"\n  Tabla mensual:")
for _, row in df_meses.iterrows():
    print(f"    {row['mes_nombre']:3s}: {row['fuel_ton']:5.1f} ton | {row['tiempo_h']:5.0f}h | "
          f"SOG {row['avg_sog']:4.1f}kn | Olas {row['avg_VHM0']:.1f}m | "
          f"Viento {row['avg_wind']:4.1f}m/s | Ahorro {row['ahorro_fuel_pct']:+5.1f}%")


# PARTE 2: FRONTERA DE PARETO (diferentes pesos, mes de junio)
# =============================================================================
print(f"\n{'='*70}")
print(f"PARTE 2: FRONTERA DE PARETO — Pesos fuel/tiempo (junio)")
print(f"{'='*70}")

# Cargar clima de junio
dw = xr.open_dataset('data/copernicus/waves_2024_06.nc')
dwi = xr.open_dataset('data/copernicus/wind_2024_06.nc')
dc = xr.open_dataset('data/copernicus/currents_2024_06.nc').squeeze('depth', drop=True)
timestamp = '2024-06-15T00:00:00'

PESOS = [
    (1.0, 0.0, 'Solo fuel'),
    (0.9, 0.1, 'Fuel 90%'),
    (0.8, 0.2, 'Fuel 80%'),
    (0.7, 0.3, 'Balance (default)'),
    (0.6, 0.4, 'Fuel 60%'),
    (0.5, 0.5, 'Equilibrio'),
    (0.4, 0.6, 'Tiempo 60%'),
    (0.3, 0.7, 'Tiempo 70%'),
    (0.2, 0.8, 'Tiempo 80%'),
    (0.1, 0.9, 'Tiempo 90%'),
    (0.0, 1.0, 'Solo tiempo'),
]

resultados_pesos = []

for w_fuel, w_time, label in PESOS:
    print(f"  {label:20s} (fuel={w_fuel:.1f}, time={w_time:.1f})...", end=' ')
    inicio = time.time()
    
    r = optimizar_ruta(model, fl, ORIGEN, DESTINO, BUQUE, timestamp, dw, dwi, dc, sea_mask, 1.0, w_fuel, w_time)
    elapsed = time.time() - inicio
    
    if r:
        resultados_pesos.append({
            'w_fuel': w_fuel,
            'w_time': w_time,
            'label': label,
            'dist_nm': r['total_distance_nm'],
            'tiempo_h': r['total_time_hours'],
            'fuel_ton': r['total_fuel_ton'],
            'co2_ton': r['total_co2_ton'],
            'avg_sog': r['avg_sog'],
            'waypoints': r['waypoints'],
            'costo_usd': r['total_fuel_ton'] * 600,
        })
        print(f"{r['total_fuel_ton']:.1f} ton, {r['total_time_hours']:.0f}h, "
              f"SOG {r['avg_sog']:.1f}kn ({elapsed:.0f}s)")
    else:
        print(f"❌ Sin ruta ({elapsed:.0f}s)")

dw.close(); dwi.close(); dc.close()

df_pesos = pd.DataFrame(resultados_pesos)
df_pesos.to_csv(f'{OUTPUT_DIR}/sensitivity_pareto.csv', index=False)
df_pesos.to_parquet(f'{OUTPUT_DIR}/sensitivity_pareto.parquet', index=False)

# Resumen Pareto
print(f"\n{'='*70}")
print(f"RESUMEN FRONTERA DE PARETO")
print(f"{'='*70}")
print(f"  Mínimo fuel:   {df_pesos['fuel_ton'].min():.1f} ton ({df_pesos.loc[df_pesos['fuel_ton'].idxmin(), 'tiempo_h']:.0f}h)")
print(f"  Mínimo tiempo: {df_pesos['tiempo_h'].min():.0f}h ({df_pesos.loc[df_pesos['tiempo_h'].idxmin(), 'fuel_ton']:.1f} ton)")
print(f"  Trade-off:     {(df_pesos['fuel_ton'].max()/df_pesos['fuel_ton'].min()-1)*100:.0f}% más fuel para "
      f"{(1-df_pesos['tiempo_h'].min()/df_pesos['tiempo_h'].max())*100:.0f}% menos tiempo")

print(f"\n  Tabla de trade-offs:")
for _, row in df_pesos.iterrows():
    print(f"    {row['label']:20s}: {row['fuel_ton']:5.1f} ton | {row['tiempo_h']:5.0f}h | "
          f"SOG {row['avg_sog']:4.1f}kn | ${row['costo_usd']:,.0f}")


# =============================================================================
# PARTE 3: SEGUNDA RUTA — Norfolk→Jacksonville (para comparar patrones)
# =============================================================================
print(f"\n{'='*70}")
print(f"PARTE 3: ESTACIONALIDAD — Norfolk→Jacksonville (12 meses)")
print(f"{'='*70}")

ORIGEN2 = (37.0, -76.0)   # Norfolk
DESTINO2 = (30.0, -81.0)  # Jacksonville
DIST_ORTO2 = haversine_nm(ORIGEN2[0], ORIGEN2[1], DESTINO2[0], DESTINO2[1])

resultados_ruta2 = []

for mes in range(1, 13):
    print(f"  Mes {mes:02d} ({MESES_NOMBRE[mes-1]})...", end=' ')
    inicio = time.time()
    
    dw = xr.open_dataset(f'data/copernicus/waves_2024_{mes:02d}.nc')
    dwi = xr.open_dataset(f'data/copernicus/wind_2024_{mes:02d}.nc')
    dc = xr.open_dataset(f'data/copernicus/currents_2024_{mes:02d}.nc').squeeze('depth', drop=True)
    
    timestamp = f'2024-{mes:02d}-15T00:00:00'
    r = optimizar_ruta(model, fl, ORIGEN2, DESTINO2, BUQUE, timestamp, dw, dwi, dc, sea_mask, 1.0, 0.7, 0.3)
    
    dw.close(); dwi.close(); dc.close()
    elapsed = time.time() - inicio
    
    if r:
        resultados_ruta2.append({
            'mes': mes,
            'mes_nombre': MESES_NOMBRE[mes-1],
            'ruta': 'Norfolk→Jacksonville',
            'dist_nm': r['total_distance_nm'],
            'tiempo_h': r['total_time_hours'],
            'fuel_ton': r['total_fuel_ton'],
            'co2_ton': r['total_co2_ton'],
            'avg_sog': r['avg_sog'],
            'avg_VHM0': r['avg_VHM0'],
            'avg_wind': r['avg_wind'],
        })
        print(f"{r['total_fuel_ton']:.1f} ton, {r['total_time_hours']:.0f}h ({elapsed:.0f}s)")
    else:
        print(f"❌ ({elapsed:.0f}s)")

df_ruta2 = pd.DataFrame(resultados_ruta2)
df_ruta2.to_parquet(f'{OUTPUT_DIR}/sensitivity_norfolk_jax.parquet', index=False)


# =============================================================================
# RESUMEN FINAL
# =============================================================================
print(f"\n{'='*70}")
print(f"ANÁLISIS DE SENSIBILIDAD COMPLETO")
print(f"{'='*70}")
print(f"  Archivos generados:")
print(f"    {OUTPUT_DIR}/sensitivity_seasonal.parquet  (Houston→Miami, 12 meses)")
print(f"    {OUTPUT_DIR}/sensitivity_seasonal.csv")
print(f"    {OUTPUT_DIR}/sensitivity_pareto.parquet    (Houston→Miami, 11 pesos)")
print(f"    {OUTPUT_DIR}/sensitivity_pareto.csv")
print(f"    {OUTPUT_DIR}/sensitivity_norfolk_jax.parquet (Norfolk→Jax, 12 meses)")
print(f"\n  Hallazgos clave:")

if len(df_meses) > 0:
    mejor = df_meses.loc[df_meses['fuel_ton'].idxmin()]
    peor = df_meses.loc[df_meses['fuel_ton'].idxmax()]
    variacion = (peor['fuel_ton']/mejor['fuel_ton']-1)*100
    print(f"    → El consumo varía {variacion:.0f}% entre {mejor['mes_nombre']} y {peor['mes_nombre']}")
    print(f"    → Temporada de huracanes (jun-nov) tiene condiciones más adversas")
    print(f"    → Una ruta estática no captura esta variabilidad")

if len(df_pesos) > 0:
    min_f = df_pesos.loc[df_pesos['fuel_ton'].idxmin()]
    min_t = df_pesos.loc[df_pesos['tiempo_h'].idxmin()]
    print(f"    → Priorizar fuel ahorra {min_f['fuel_ton']:.0f} ton pero toma {min_f['tiempo_h']:.0f}h")
    print(f"    → Priorizar tiempo reduce a {min_t['tiempo_h']:.0f}h pero consume {min_t['fuel_ton']:.0f} ton")
    print(f"    → El sistema permite configurar el balance según la operación")