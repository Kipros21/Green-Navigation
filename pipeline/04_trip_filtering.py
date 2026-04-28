import pandas as pd
import time
import gc

# CARGAR ESTADÍSTICAS DE VIAJES
trip_stats = pd.read_parquet('data/trip_stats.parquet')
total_viajes_inicial = len(trip_stats)
print(f"FILTROS ADICIONALES SOBRE VIAJES")
print(f"Viajes de entrada: {total_viajes_inicial:,}")

# FILTRO 1: Duración > 24 horas
trip_stats = trip_stats[trip_stats['duracion_horas'] > 24]
post_duracion = len(trip_stats)
print(f"\nFILTRO 1 - Duración > 24 horas:")
print(f"  Eliminados: {total_viajes_inicial - post_duracion:,}")
print(f"  Restantes:  {post_duracion:,}")

# FILTRO 2: Eliminar viajes con SOG prácticamente nulo
trip_stats = trip_stats[
    (trip_stats['sog_mean'] > 1) & 
    (trip_stats['sog_max'] > 1)
]
post_sog = len(trip_stats)
print(f"\nFILTRO 2 - SOG mean > 1 y SOG max > 1:")
print(f"  Eliminados: {post_duracion - post_sog:,}")
print(f"  Restantes:  {post_sog:,}")

# SET DE TRIP_IDs VÁLIDOS
trips_validos = set(trip_stats['trip_id'])

print(f"RESUMEN DE FILTROS")
print(f"  Viajes iniciales:     {total_viajes_inicial:,}")
print(f"  Viajes finales:       {post_sog:,}")
print(f"  Eliminados totales:   {total_viajes_inicial - post_sog:,}")
print(f"  Buques únicos:        {trip_stats['mmsi'].nunique():,}")

# Estadísticas actualizadas
print(f"\nESTADÍSTICAS DE VIAJES FILTRADOS:")
print(trip_stats[['n_pings', 'duracion_horas', 'sog_mean', 'sog_max']].describe().round(2))

# Distribución de duración actualizada
bins = [24, 48, 72, 168, 336, 720, float('inf')]
labels = ['1-2 días', '2-3 días', '3-7 días', '1-2 sem', '2-4 sem', '>4 sem']
trip_stats['rango_duracion'] = pd.cut(trip_stats['duracion_horas'], bins=bins, labels=labels)
print(f"\nDISTRIBUCIÓN DE DURACIÓN:")
print(trip_stats['rango_duracion'].value_counts().sort_index().to_string())

# Guardar trip_stats filtrado
trip_stats.to_parquet('data/trip_stats_filtered.parquet', index=False)

# PROPAGAR FILTRO A LOS LOGS (mes a mes)
print(f"PROPAGANDO FILTROS A LOGS...")

total_pings_entrada = 0
total_pings_salida = 0

for mes in range(1, 13):
    inicio = time.time()
    ruta = f'data/logs_trips_{mes:02d}.parquet'
    
    df = pd.read_parquet(ruta)
    pings_entrada = len(df)
    
    # Filtrar solo pings de viajes válidos
    df = df[df['trip_id'].isin(trips_validos)]
    pings_salida = len(df)
    
    # Guardar logs filtrados (sobreescribir o nuevo archivo)
    df.to_parquet(f'data/logs_final_{mes:02d}.parquet', index=False)
    
    elapsed = time.time() - inicio
    total_pings_entrada += pings_entrada
    total_pings_salida += pings_salida
    
    print(f"  Mes {mes:02d}: {pings_entrada:,} → {pings_salida:,} pings ({elapsed:.1f}s)")
    
    del df
    gc.collect()

print(f"REPORTE FINAL")
print(f"  Pings entrada (12 meses):  {total_pings_entrada:,}")
print(f"  Pings finales:             {total_pings_salida:,}")
print(f"  Retención de pings:        {total_pings_salida/total_pings_entrada*100:.2f}%")
print(f"  Viajes finales:            {len(trips_validos):,}")
print(f"  Buques únicos:             {trip_stats['mmsi'].nunique():,}")
print(f"\nArchivos generados:")
print(f"  data/trip_stats_filtered.parquet")
print(f"  data/logs_final_01.parquet ... data/logs_final_12.parquet")