import pandas as pd
import numpy as np
import time
import gc

# CARGA DEL CATÁLOGO DE BUQUES LIMPIOS
ships_clean = pd.read_parquet('data/ships_clean.parquet')
mmsi_validos = set(ships_clean['MMSI'].unique())
print(f"MMSI válidos de ships_clean: {len(mmsi_validos):,}")

# CONFIGURACIÓN DE VALIDACIONES
LAT_MIN, LAT_MAX = -90, 90
LON_MIN, LON_MAX = -180, 180
SOG_MIN, SOG_MAX = 0, 30
COG_MIN, COG_MAX = 0, 360
HEADING_MIN, HEADING_MAX = 0, 360
HEADING_NO_DISPONIBLE = 511.0
STATUS_NAVEGACION = [0, 3, 4]
VELOCIDAD_MAX_IMPLICITA = 35  # nudos

# FUNCIONES AUXILIARES
def haversine_nm(lat1, lon1, lat2, lon2):
    """Distancia en millas náuticas usando Haversine"""
    R = 3440.065
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    c = 2 * np.arcsin(np.sqrt(a))
    return R * c


def validar_saltos_espaciales(df, vel_max=VELOCIDAD_MAX_IMPLICITA):
    """
    Detecta y elimina pings con saltos espaciales imposibles.
    """
    df = df.sort_values(['MMSI', 'BaseDateTime']).reset_index(drop=True)
    
    df['LAT_prev'] = df.groupby('MMSI')['LAT'].shift(1)
    df['LON_prev'] = df.groupby('MMSI')['LON'].shift(1)
    df['time_prev'] = df.groupby('MMSI')['BaseDateTime'].shift(1)
    
    mask = df['LAT_prev'].notna()
    
    df.loc[mask, 'dist_nm'] = haversine_nm(
        df.loc[mask, 'LAT_prev'], df.loc[mask, 'LON_prev'],
        df.loc[mask, 'LAT'], df.loc[mask, 'LON']
    )
    
    df.loc[mask, 'delta_horas'] = (
        (df.loc[mask, 'BaseDateTime'] - df.loc[mask, 'time_prev'])
        .dt.total_seconds() / 3600
    )
    
    df.loc[mask, 'vel_implicita'] = (
        df.loc[mask, 'dist_nm'] / 
        df.loc[mask, 'delta_horas'].replace(0, np.nan)
    )
    
    saltos = (df['vel_implicita'] > vel_max).sum()
    total_con_prev = mask.sum()
    
    df = df[
        (df['vel_implicita'].isna()) |
        (df['vel_implicita'] <= vel_max)
    ]
    
    df = df.drop(columns=['LAT_prev', 'LON_prev', 'time_prev', 
                           'dist_nm', 'delta_horas', 'vel_implicita'])
    
    return df, saltos, total_con_prev

# PROCESAMIENTO MES A MES
reporte_mensual = []

print(f"\n{'='*70}")
print(f"PROCESAMIENTO DE LOGS - MES A MES")
print(f"{'='*70}")

for mes in range(1, 13):
    inicio = time.time()
    ruta = f'data/2024_NOAA_AIS_logs_{mes:02d}.parquet'
    
    print(f"\n--- Mes {mes:02d} ---")
    
    # Leer el mes completo
    df = pd.read_parquet(ruta)
    total_mes = len(df)
    print(f"  Total registros crudos: {total_mes:,}")
    
    # FILTRO 1: Solo MMSI de cargueros/tanqueros
    df = df[df['MMSI'].isin(mmsi_validos)]
    post_mmsi = len(df)
    gc.collect()
    
    # FILTRO 2: Coordenadas válidas
    df = df[
        (df['LAT'] >= LAT_MIN) & (df['LAT'] <= LAT_MAX) &
        (df['LON'] >= LON_MIN) & (df['LON'] <= LON_MAX)
    ]
    df = df[~((df['LAT'] == 0) & (df['LON'] == 0))]
    post_coords = len(df)
    
    # FILTRO 3: SOG en rango válido
    df = df[(df['SOG'] >= SOG_MIN) & (df['SOG'] <= SOG_MAX)]
    post_sog = len(df)
    
    # FILTRO 4: COG y Heading
    df = df[(df['COG'] >= COG_MIN) & (df['COG'] <= COG_MAX)]
    df['Heading'] = df['Heading'].replace(HEADING_NO_DISPONIBLE, np.nan)
    df = df[
        (df['Heading'].isna()) |
        ((df['Heading'] >= HEADING_MIN) & (df['Heading'] <= HEADING_MAX))
    ]
    post_heading = len(df)
    
    # FILTRO 5: Status de navegación activa
    df = df[df['Status'].isin(STATUS_NAVEGACION)]
    post_status = len(df)
    
    # FILTRO 6: BaseDateTime válido
    df['BaseDateTime'] = pd.to_datetime(df['BaseDateTime'], errors='coerce')
    df = df[df['BaseDateTime'].notna()]
    df = df[
        (df['BaseDateTime'] >= '2024-01-01') &
        (df['BaseDateTime'] < '2025-01-01')
    ]
    post_fecha = len(df)
    
    # FILTRO 7: Duplicados exactos
    df = df.drop_duplicates(subset=['MMSI', 'BaseDateTime'], keep='first')
    post_dedup = len(df)
    
    # FILTRO 8: Saltos espaciales imposibles
    df, saltos, total_con_prev = validar_saltos_espaciales(df)
    post_saltos = len(df)
    
    # Ordenar y guardar mes limpio
    df = df.sort_values(['MMSI', 'BaseDateTime']).reset_index(drop=True)
    df.to_parquet(f'data/logs_clean_{mes:02d}.parquet', index=False)
    
    elapsed = time.time() - inicio
    
    reporte = {
        'mes': mes,
        'total_crudo': total_mes,
        'post_mmsi': post_mmsi,
        'post_coords': post_coords,
        'post_sog': post_sog,
        'post_heading': post_heading,
        'post_status': post_status,
        'post_fecha': post_fecha,
        'post_dedup': post_dedup,
        'saltos_imposibles': saltos,
        'post_saltos': post_saltos,
        'retencion_pct': round(post_saltos / total_mes * 100, 2),
        'tiempo_seg': round(elapsed, 1)
    }
    reporte_mensual.append(reporte)
    
    print(f"  Post MMSI:        {post_mmsi:,}")
    print(f"  Post coordenadas: {post_coords:,}")
    print(f"  Post SOG:         {post_sog:,}")
    print(f"  Post Heading:     {post_heading:,}")
    print(f"  Post Status:      {post_status:,}")
    print(f"  Post fecha:       {post_fecha:,}")
    print(f"  Post dedup:       {post_dedup:,}")
    print(f"  Saltos imposibles:{saltos:,}")
    print(f"  Post saltos:      {post_saltos:,}")
    print(f"  Retención: {reporte['retencion_pct']}% | Tiempo: {elapsed:.1f}s")
    
    del df
    gc.collect()

# REPORTE FINAL CONSOLIDADO
df_reporte = pd.DataFrame(reporte_mensual)

total_crudo = df_reporte['total_crudo'].sum()
total_final = df_reporte['post_saltos'].sum()
total_saltos = df_reporte['saltos_imposibles'].sum()

print(f"REPORTE FINAL DE CALIDAD - LOGS")
print(f"  Total registros crudos (12 meses):  {total_crudo:,}")
print(f"  Total registros limpios:            {total_final:,}")
print(f"  Total saltos imposibles eliminados: {total_saltos:,}")
print(f"  Tasa de retención global:           {total_final/total_crudo*100:.2f}%")

print(f"\nRESUMEN POR MES:")
print(df_reporte[['mes', 'total_crudo', 'post_saltos', 'retencion_pct', 'tiempo_seg']].to_string(index=False))

# Guardar reporte
df_reporte.to_csv('data/logs_reporte_calidad.csv', index=False)
print(f"\nReporte guardado en: data/logs_reporte_calidad.csv")
print(f"Archivos limpios: data/logs_clean_01.parquet ... data/logs_clean_12.parquet")

# ESTADÍSTICAS DE MUESTRA (un solo mes para no consumir memoria)
print(f"\nESTADÍSTICAS DE MUESTRA (mes 01):")
muestra = pd.read_parquet('data/logs_clean_01.parquet')
print(muestra[['LAT', 'LON', 'SOG', 'COG', 'Heading', 'Status']].describe().round(2))
print(f"\nDistribución de Status:")
print(muestra['Status'].value_counts().sort_index().to_string())
print(f"\nBuques únicos en enero: {muestra['MMSI'].nunique():,}")
del muestra
gc.collect()