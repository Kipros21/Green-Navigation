"""
FILTRO DE TIERRA PARA EL GRAFO OCEÁNICO

Genera máscara tierra/mar usando SOLO olas y corrientes de Copernicus.
El dataset de viento NO se usa porque no tiene NaN sobre tierra
(cubre toda la grilla incluyendo continentes).

Un nodo es "mar" si al menos UNO de {olas, corrientes} tiene datos válidos
en un radio alrededor del punto.
"""

import numpy as np
import xarray as xr
import pandas as pd
import pickle
import os
import time

# CONFIGURACIÓN
COPERNICUS_DIR = "data/copernicus"
OUTPUT_DIR = "data/routing"
os.makedirs(OUTPUT_DIR, exist_ok=True)

GRAPH_RESOLUTION = 1.0
LAT_MIN, LAT_MAX = 8.0, 52.0
LON_MIN, LON_MAX = -100.0, -60.0

# PASO 1: CARGAR SOLO OLAS Y CORRIENTES (no viento)
print(f"{'='*70}")
print(f"GENERACIÓN DE MÁSCARA TIERRA/MAR (v2 — sin viento)")
print(f"{'='*70}")
print(f"Nota: Se excluye viento porque no tiene NaN sobre tierra.")
print(f"      Se usan solo olas (VHM0) y corrientes (uo) como referencia.\n")

ds_waves = xr.open_dataset(f'{COPERNICUS_DIR}/waves_2024_01.nc')
ds_currents = xr.open_dataset(f'{COPERNICUS_DIR}/currents_2024_01.nc').squeeze('depth', drop=True)

# Olas
waves_data = ds_waves['VHM0'].isel(time=0).values
waves_lats = ds_waves['latitude'].values
waves_lons = ds_waves['longitude'].values
waves_sea = ~np.isnan(waves_data)
print(f"Olas: {waves_lats.shape[0]}x{waves_lons.shape[0]}, "
      f"{waves_sea.sum():,} mar, {(~waves_sea).sum():,} tierra")

# Corrientes
curr_data = ds_currents['uo'].isel(time=0).values
curr_lats = ds_currents['latitude'].values
curr_lons = ds_currents['longitude'].values
curr_sea = ~np.isnan(curr_data)
print(f"Corrientes: {curr_lats.shape[0]}x{curr_lons.shape[0]}, "
      f"{curr_sea.sum():,} mar, {(~curr_sea).sum():,} tierra")

ds_waves.close()
ds_currents.close()

# PASO 2: GENERAR MÁSCARA CON RADIO AJUSTADO
print(f"\nGenerando máscara para grilla {GRAPH_RESOLUTION}°...")
print(f"Radio de búsqueda: 0.45° (menor que la mitad de la resolución)")
print(f"Esto asegura que nodos sobre tierra continental no se clasifiquen como mar\n")

lats_grafo = np.arange(LAT_MIN, LAT_MAX + GRAPH_RESOLUTION, GRAPH_RESOLUTION)
lons_grafo = np.arange(LON_MIN, LON_MAX + GRAPH_RESOLUTION, GRAPH_RESOLUTION)
total_nodos = len(lats_grafo) * len(lons_grafo)

RADIO = 0.45  # Grados — radio pequeño para evitar falsos positivos costeros

mascara = {}
n_mar = 0
n_tierra = 0

inicio = time.time()

for i, lat in enumerate(lats_grafo):
    for lon in lons_grafo:
        nodo = (round(lat, 2), round(lon, 2))
        es_mar = False
        
        # Verificar en olas
        lat_m = (waves_lats >= lat - RADIO) & (waves_lats <= lat + RADIO)
        lon_m = (waves_lons >= lon - RADIO) & (waves_lons <= lon + RADIO)
        if lat_m.any() and lon_m.any():
            sub = waves_data[np.ix_(lat_m, lon_m)]
            # Requiere que la MAYORÍA de celdas sean mar (no solo una)
            valid_ratio = np.sum(~np.isnan(sub)) / sub.size if sub.size > 0 else 0
            if valid_ratio > 0.5:
                es_mar = True
        
        # Si olas dice tierra, verificar corrientes como segunda opinión
        if not es_mar:
            lat_m = (curr_lats >= lat - RADIO) & (curr_lats <= lat + RADIO)
            lon_m = (curr_lons >= lon - RADIO) & (curr_lons <= lon + RADIO)
            if lat_m.any() and lon_m.any():
                sub = curr_data[np.ix_(lat_m, lon_m)]
                valid_ratio = np.sum(~np.isnan(sub)) / sub.size if sub.size > 0 else 0
                if valid_ratio > 0.5:
                    es_mar = True
        
        mascara[nodo] = es_mar
        if es_mar:
            n_mar += 1
        else:
            n_tierra += 1
    
    if (i + 1) % 10 == 0:
        print(f"  Procesadas {i+1}/{len(lats_grafo)} filas...")

elapsed = time.time() - inicio
print(f"\nCompletado en {elapsed:.1f}s")
print(f"  Nodos de mar:    {n_mar:,} ({n_mar/total_nodos*100:.1f}%)")
print(f"  Nodos de tierra: {n_tierra:,} ({n_tierra/total_nodos*100:.1f}%)")

# PASO 3: GUARDAR
with open(f'{OUTPUT_DIR}/sea_mask.pkl', 'wb') as f:
    pickle.dump(mascara, f)

mask_records = [{'lat': k[0], 'lon': k[1], 'is_sea': v} for k, v in mascara.items()]
df_mask = pd.DataFrame(mask_records)
df_mask.to_parquet(f'{OUTPUT_DIR}/sea_mask.parquet', index=False)

print(f"\nGuardado: {OUTPUT_DIR}/sea_mask.pkl")
print(f"Guardado: {OUTPUT_DIR}/sea_mask.parquet")

# PASO 4: VERIFICACIÓN
print(f"VERIFICACIÓN DE PUNTOS CONOCIDOS")

puntos = {
    'Houston, TX (tierra)':       (29.76, -95.37, False),
    'Miami, FL (costa)':          (25.76, -80.19, True),
    'Centro Golfo (mar)':         (26.0,  -90.0,  True),
    'Atlanta, GA (tierra)':       (33.75, -84.39, False),
    'Bahamas (mar)':              (25.0,  -77.0,  True),
    'Nueva York (costa)':         (40.71, -74.01, True),
    'Centro Florida (tierra)':    (28.5,  -82.0,  False),
    'Dallas, TX (tierra)':        (32.78, -96.80, False),
    'Offshore Louisiana (mar)':   (28.0,  -91.0,  True),
    'Norfolk, VA (costa)':        (36.85, -76.29, True),
    'Jackson, MS (tierra)':       (32.30, -90.18, False),
    'Memphis, TN (tierra)':       (35.15, -90.05, False),
    'Cayo Hueso, FL (mar)':       (24.55, -81.78, True),
    'Bermudas (mar)':             (32.32, -64.76, True),
    'Charlotte, NC (tierra)':     (35.22, -80.84, False),
}

aciertos = 0
total = len(puntos)

for nombre, (lat, lon, esperado) in puntos.items():
    nodo = min(mascara.keys(), key=lambda n: abs(n[0]-lat) + abs(n[1]-lon))
    resultado = mascara[nodo]
    ok = resultado == esperado
    aciertos += ok
    icon = "✅" if ok else "❌"
    estado = "🌊 MAR" if resultado else "🏔️ TIERRA"
    print(f"  {icon} {nombre:35s} nodo ({nodo[0]:5.0f},{nodo[1]:6.0f}) = {estado}")

print(f"\nPrecisión: {aciertos}/{total} ({aciertos/total*100:.0f}%)")

if aciertos < total * 0.8:
    print(f"\n  Precisión baja. Posibles causas:")
    print(f"   - Radio de búsqueda muy grande (ajustar RADIO)")
    print(f"   - Resolución 1° agrupa costa con tierra")
    print(f"   Nota: nodos costeros son ambiguos por naturaleza a 1° (~110km)")
else:
    print(f"\n✅ Máscara validada correctamente.")

# RESUMEN
print(f"MÁSCARA v2 GENERADA")
print(f"  Resolución:         {GRAPH_RESOLUTION}°")
print(f"  Fuentes:            Olas (VHM0) + Corrientes (uo)")
print(f"  Criterio:           >50% celdas válidas en radio {RADIO}°")
print(f"  Total nodos:        {total_nodos:,}")
print(f"  Navegables (mar):   {n_mar:,}")
print(f"  Bloqueados (tierra):{n_tierra:,}")
print(f"  Precisión test:     {aciertos}/{total}")