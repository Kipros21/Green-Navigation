import pandas as pd
import numpy as np
import time
import gc

# PARÁMETROS DE SEGMENTACIÓN
GAP_HORAS = 6          # Gap temporal para iniciar nuevo viaje
MIN_DURACION_HORAS = 12 # Duración mínima de un viaje para conservarlo
MIN_PINGS = 20          # Mínimo de pings por viaje

# FUNCIÓN DE SEGMENTACIÓN
def segmentar_viajes(df, gap_horas=GAP_HORAS):
    """
    Asigna un trip_id a cada ping basándose en gaps temporales.
    Debe recibir un DataFrame ya ordenado por [MMSI, BaseDateTime].
    """
    df = df.sort_values(['MMSI', 'BaseDateTime']).reset_index(drop=True)
    
    # Calcular diferencia temporal entre pings consecutivos del mismo buque
    df['time_prev'] = df.groupby('MMSI')['BaseDateTime'].shift(1)
    df['delta_horas'] = (
        (df['BaseDateTime'] - df['time_prev']).dt.total_seconds() / 3600
    )
    
    # Un nuevo viaje inicia cuando:
    # 1. Es el primer ping del buque (time_prev es NaT)
    # 2. El gap temporal supera el umbral
    df['nuevo_viaje'] = (
        (df['time_prev'].isna()) | 
        (df['delta_horas'] > gap_horas)
    ).astype(int)
    
    # Asignar trip_id como suma acumulada de "nuevo_viaje"
    df['trip_id'] = df['nuevo_viaje'].cumsum()
    
    # Limpiar columnas auxiliares
    df = df.drop(columns=['time_prev', 'delta_horas', 'nuevo_viaje'])
    
    return df


def filtrar_viajes(df, min_duracion_horas=MIN_DURACION_HORAS, min_pings=MIN_PINGS):
    """
    Filtra viajes que no cumplen los criterios mínimos de duración y pings.
    Retorna el DataFrame filtrado y las estadísticas de filtrado.
    """
    # Calcular estadísticas por viaje
    stats_viaje = df.groupby('trip_id').agg(
        mmsi=('MMSI', 'first'),
        n_pings=('BaseDateTime', 'count'),
        inicio=('BaseDateTime', 'min'),
        fin=('BaseDateTime', 'max'),
        lat_inicio=('LAT', 'first'),
        lon_inicio=('LON', 'first'),
        lat_fin=('LAT', 'last'),
        lon_fin=('LON', 'last'),
        sog_mean=('SOG', 'mean'),
        sog_max=('SOG', 'max')
    ).reset_index()
    
    stats_viaje['duracion_horas'] = (
        (stats_viaje['fin'] - stats_viaje['inicio']).dt.total_seconds() / 3600
    )
    
    total_viajes = len(stats_viaje)
    
    # Aplicar filtros
    viajes_validos = stats_viaje[
        (stats_viaje['duracion_horas'] >= min_duracion_horas) &
        (stats_viaje['n_pings'] >= min_pings)
    ]
    
    viajes_validos_ids = set(viajes_validos['trip_id'])
    viajes_eliminados = total_viajes - len(viajes_validos)
    
    # Filtrar pings
    df_filtrado = df[df['trip_id'].isin(viajes_validos_ids)]
    
    return df_filtrado, viajes_validos, total_viajes, viajes_eliminados

# PROCESAMIENTO MES A MES
reporte_mensual = []
all_trip_stats = []

# Contador global de trip_id para que sea único entre meses
trip_id_offset = 0

print(f"{'='*70}")
print(f"SEGMENTACIÓN DE VIAJES")
print(f"Parámetros: gap={GAP_HORAS}h | duración mín={MIN_DURACION_HORAS}h | pings mín={MIN_PINGS}")
print(f"{'='*70}")

for mes in range(1, 13):
    inicio = time.time()
    ruta = f'data/logs_clean_{mes:02d}.parquet'
    
    print(f"\n--- Mes {mes:02d} ---")
    
    df = pd.read_parquet(ruta)
    total_pings = len(df)
    print(f"  Pings de entrada: {total_pings:,}")
    
    # Segmentar viajes
    df = segmentar_viajes(df, gap_horas=GAP_HORAS)
    
    # Ajustar trip_id para que sea único globalmente
    df['trip_id'] = df['trip_id'] + trip_id_offset
    
    # Filtrar viajes cortos
    df, stats_viaje, total_viajes, viajes_eliminados = filtrar_viajes(df)
    
    # Actualizar offset para el siguiente mes
    if len(df) > 0:
        trip_id_offset = df['trip_id'].max() + 1
    
    post_filtro_pings = len(df)
    viajes_finales = df['trip_id'].nunique()
    
    # Guardar pings segmentados y filtrados
    df = df.sort_values(['MMSI', 'BaseDateTime']).reset_index(drop=True)
    df.to_parquet(f'data/logs_trips_{mes:02d}.parquet', index=False)
    
    # Guardar estadísticas de viajes del mes
    stats_viaje['mes'] = mes
    all_trip_stats.append(stats_viaje)
    
    elapsed = time.time() - inicio
    
    reporte = {
        'mes': mes,
        'pings_entrada': total_pings,
        'viajes_detectados': total_viajes,
        'viajes_eliminados': viajes_eliminados,
        'viajes_finales': viajes_finales,
        'pings_finales': post_filtro_pings,
        'pings_eliminados_pct': round((1 - post_filtro_pings / total_pings) * 100, 2),
        'tiempo_seg': round(elapsed, 1)
    }
    reporte_mensual.append(reporte)
    
    print(f"  Viajes detectados:  {total_viajes:,}")
    print(f"  Viajes eliminados:  {viajes_eliminados:,} (cortos o pocos pings)")
    print(f"  Viajes finales:     {viajes_finales:,}")
    print(f"  Pings finales:      {post_filtro_pings:,} (-{reporte['pings_eliminados_pct']}%)")
    print(f"  Tiempo: {elapsed:.1f}s")
    
    del df
    gc.collect()

# CONSOLIDAR ESTADÍSTICAS DE VIAJES
print(f"\nConsolidando estadísticas de viajes...")
trip_stats = pd.concat(all_trip_stats, ignore_index=True)
trip_stats.to_parquet('data/trip_stats.parquet', index=False)

# REPORTE FINAL CONSOLIDADO
df_reporte = pd.DataFrame(reporte_mensual)

total_pings_entrada = df_reporte['pings_entrada'].sum()
total_pings_final = df_reporte['pings_finales'].sum()
total_viajes_detectados = df_reporte['viajes_detectados'].sum()
total_viajes_finales = df_reporte['viajes_finales'].sum()

print(f"REPORTE FINAL - SEGMENTACIÓN DE VIAJES")
print(f"  Pings de entrada (12 meses):    {total_pings_entrada:,}")
print(f"  Pings finales:                  {total_pings_final:,}")
print(f"  Viajes detectados:              {total_viajes_detectados:,}")
print(f"  Viajes que pasaron el filtro:   {total_viajes_finales:,}")
print(f"  Viajes eliminados:              {total_viajes_detectados - total_viajes_finales:,}")
print(f"  Buques únicos con viajes:       {trip_stats['mmsi'].nunique():,}")

print(f"\nRESUMEN POR MES:")
print(df_reporte[['mes', 'pings_entrada', 'viajes_finales', 'pings_finales', 'tiempo_seg']].to_string(index=False))

# ESTADÍSTICAS DE LOS VIAJES
print(f"\nESTADÍSTICAS DE VIAJES VÁLIDOS:")
print(trip_stats[['n_pings', 'duracion_horas', 'sog_mean', 'sog_max']].describe().round(2))

# Distribución de duración de viajes
print(f"\nDISTRIBUCIÓN DE DURACIÓN DE VIAJES:")
bins = [0, 24, 48, 72, 168, 336, 720, float('inf')]
labels = ['12-24h', '1-2 días', '2-3 días', '3-7 días', '1-2 sem', '2-4 sem', '>4 sem']
trip_stats['rango_duracion'] = pd.cut(trip_stats['duracion_horas'], bins=bins, labels=labels)
print(trip_stats['rango_duracion'].value_counts().sort_index().to_string())

# Guardar reporte
df_reporte.to_csv('data/trips_reporte_segmentacion.csv', index=False)
print(f"\nReporte guardado en: data/trips_reporte_segmentacion.csv")
print(f"Stats de viajes guardados en: data/trip_stats.parquet")
print(f"Logs con trip_id: data/logs_trips_01.parquet ... data/logs_trips_12.parquet")