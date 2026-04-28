import pandas as pd
import numpy as np
import xarray as xr
import time
import gc
import os

# CONFIGURACIÓN
COPERNICUS_DIR = "data/copernicus"
LOGS_DIR = "data"
OUTPUT_DIR = "data"
YEAR = 2024

# Tamaño de chunk para procesar pings (evitar picos de memoria)
CHUNK_SIZE = 500_000

# FUNCIÓN DE MATCHING PARA UN CHUNK DE PINGS
def match_chunk_with_dataset(ds, ping_times, ping_lats, ping_lons, variables):
    """
    Interpola bilinealmente las variables del dataset a las posiciones/tiempos
    de los pings AIS usando xarray.interp.
    
    Retorna un dict con los valores interpolados para cada variable.
    """
    # Crear DataArrays de coordenadas para la interpolación
    results = ds.interp(
        latitude=xr.DataArray(ping_lats, dims="points"),
        longitude=xr.DataArray(ping_lons, dims="points"),
        time=xr.DataArray(ping_times, dims="points"),
        method="linear"  # Interpolación bilineal en espacio + lineal en tiempo
    )
    
    output = {}
    for var in variables:
        values = results[var].values
        output[var] = values
    
    return output


def procesar_mes(mes):
    """
    Procesa un mes: lee los pings, los cruza con las 3 fuentes climáticas,
    y guarda el resultado enriquecido.
    """
    inicio = time.time()
    print(f"MES {mes:02d}")
    
    # Cargar pings del mes
    logs_path = os.path.join(LOGS_DIR, f"logs_region_{mes:02d}.parquet")
    df = pd.read_parquet(logs_path)
    df['BaseDateTime'] = pd.to_datetime(df['BaseDateTime'])
    total_pings = len(df)
    print(f"  Pings cargados: {total_pings:,}")
    
    # Inicializar columnas de resultado
    df['VHM0'] = np.nan
    df['VTM10'] = np.nan
    df['VMDR'] = np.nan
    df['wind_u'] = np.nan
    df['wind_v'] = np.nan
    df['current_u'] = np.nan
    df['current_v'] = np.nan
    
    # Cargar datasets de Copernicus del mes
    print(f"  Cargando datos Copernicus...")
    
    waves_path = os.path.join(COPERNICUS_DIR, f"waves_{YEAR}_{mes:02d}.nc")
    wind_path = os.path.join(COPERNICUS_DIR, f"wind_{YEAR}_{mes:02d}.nc")
    currents_path = os.path.join(COPERNICUS_DIR, f"currents_{YEAR}_{mes:02d}.nc")
    
    ds_waves = xr.open_dataset(waves_path)
    ds_wind = xr.open_dataset(wind_path)
    ds_currents = xr.open_dataset(currents_path).squeeze('depth', drop=True)
    
    print(f"    Olas: {waves_path}")
    print(f"    Viento: {wind_path}")
    print(f"    Corrientes: {currents_path}")
    
    # Procesar por chunks
    n_chunks = int(np.ceil(total_pings / CHUNK_SIZE))
    print(f"  Procesando en {n_chunks} chunks de {CHUNK_SIZE:,} pings...")
    
    for i in range(n_chunks):
        chunk_start = i * CHUNK_SIZE
        chunk_end = min((i + 1) * CHUNK_SIZE, total_pings)
        
        idx = df.index[chunk_start:chunk_end]
        ping_times = df.loc[idx, 'BaseDateTime'].values
        ping_lats = df.loc[idx, 'LAT'].values
        ping_lons = df.loc[idx, 'LON'].values
        
        # --- Olas ---
        try:
            wave_vals = match_chunk_with_dataset(
                ds_waves, ping_times, ping_lats, ping_lons,
                ['VHM0', 'VTM10', 'VMDR']
            )
            df.loc[idx, 'VHM0'] = wave_vals['VHM0']
            df.loc[idx, 'VTM10'] = wave_vals['VTM10']
            df.loc[idx, 'VMDR'] = wave_vals['VMDR']
        except Exception as e:
            print(f"    ⚠ Error olas chunk {i}: {e}")
        
        # --- Viento ---
        try:
            wind_vals = match_chunk_with_dataset(
                ds_wind, ping_times, ping_lats, ping_lons,
                ['eastward_wind', 'northward_wind']
            )
            df.loc[idx, 'wind_u'] = wind_vals['eastward_wind']
            df.loc[idx, 'wind_v'] = wind_vals['northward_wind']
        except Exception as e:
            print(f"    ⚠ Error viento chunk {i}: {e}")
        
        # --- Corrientes ---
        try:
            current_vals = match_chunk_with_dataset(
                ds_currents, ping_times, ping_lats, ping_lons,
                ['uo', 'vo']
            )
            df.loc[idx, 'current_u'] = current_vals['uo']
            df.loc[idx, 'current_v'] = current_vals['vo']
        except Exception as e:
            print(f"    ⚠ Error corrientes chunk {i}: {e}")
        
        if (i + 1) % 5 == 0 or (i + 1) == n_chunks:
            print(f"    Chunk {i+1}/{n_chunks} completado")
    
    # Cerrar datasets
    ds_waves.close()
    ds_wind.close()
    ds_currents.close()
    
    # Reporte de calidad del matching
    nans_report = {
        'VHM0': df['VHM0'].isna().sum(),
        'VTM10': df['VTM10'].isna().sum(),
        'VMDR': df['VMDR'].isna().sum(),
        'wind_u': df['wind_u'].isna().sum(),
        'wind_v': df['wind_v'].isna().sum(),
        'current_u': df['current_u'].isna().sum(),
        'current_v': df['current_v'].isna().sum(),
    }
    
    print(f"\n  REPORTE DE NaN (pings sin dato climático):")
    for var, count in nans_report.items():
        pct = count / total_pings * 100
        print(f"    {var:12s}: {count:>10,} NaN ({pct:.2f}%)")
    
    # Guardar resultado
    output_path = os.path.join(OUTPUT_DIR, f"logs_enriched_{mes:02d}.parquet")
    df.to_parquet(output_path, index=False)
    
    elapsed = time.time() - inicio
    print(f"\n  Guardado: {output_path}")
    print(f"  Tiempo: {elapsed:.1f}s ({elapsed/60:.1f} min)")
    
    del df
    gc.collect()
    
    return {
        'mes': mes,
        'total_pings': total_pings,
        'nans': nans_report,
        'tiempo_seg': round(elapsed, 1)
    }

# PROCESAMIENTO DE TODOS LOS MESES
print(f"SPACE-TIME MATCHING: AIS + COPERNICUS")
print(f"Región: Golfo México + Costa Este + Caribe")
print(f"Fuentes: Olas (3h), Viento (1h), Corrientes (6h)")
print(f"Chunk size: {CHUNK_SIZE:,} pings")

reportes = []
for mes in range(1, 13):
    reporte = procesar_mes(mes)
    reportes.append(reporte)

# REPORTE FINAL CONSOLIDADO
total_pings = sum(r['total_pings'] for r in reportes)
total_tiempo = sum(r['tiempo_seg'] for r in reportes)

print(f"REPORTE FINAL - SPACE-TIME MATCHING")
print(f"  Total pings procesados: {total_pings:,}")
print(f"  Tiempo total: {total_tiempo:.0f}s ({total_tiempo/60:.1f} min)")

# NaN promedio por variable
print(f"\n  NaN PROMEDIO POR VARIABLE:")
for var in ['VHM0', 'VTM10', 'VMDR', 'wind_u', 'wind_v', 'current_u', 'current_v']:
    total_nan = sum(r['nans'][var] for r in reportes)
    pct = total_nan / total_pings * 100
    print(f"    {var:12s}: {total_nan:>10,} NaN ({pct:.2f}%)")

print(f"\n  Archivos generados: data/logs_enriched_01.parquet ... data/logs_enriched_12.parquet")

# Resumen por mes
print(f"\nRESUMEN POR MES:")
print(f"{'mes':>4} {'pings':>12} {'tiempo':>10}")
for r in reportes:
    print(f"  {r['mes']:02d}  {r['total_pings']:>10,}  {r['tiempo_seg']:>8.1f}s")

# ESTADÍSTICAS DE MUESTRA (un mes)
print(f"\nESTADÍSTICAS DE MUESTRA (mes 01):")
muestra = pd.read_parquet('data/logs_enriched_01.parquet')
cols_clima = ['VHM0', 'VTM10', 'VMDR', 'wind_u', 'wind_v', 'current_u', 'current_v']
print(muestra[cols_clima].describe().round(3))
del muestra
gc.collect()