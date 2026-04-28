import pandas as pd
import numpy as np
import gc

# DEFINICIÓN DEL BOUNDING BOX - GOLFO MÉXICO + COSTA ESTE + CARIBE
REGION_LAT_MIN = 8
REGION_LAT_MAX = 52
REGION_LON_MIN = -100
REGION_LON_MAX = -60

print(f"FILTRO GEOGRÁFICO: GOLFO MÉXICO + COSTA ESTE + CARIBE")
print(f"  Bounding Box:")
print(f"  LAT: [{REGION_LAT_MIN}, {REGION_LAT_MAX}]")
print(f"  LON: [{REGION_LON_MIN}, {REGION_LON_MAX}]")

# FILTRAR VIAJES (ORIGEN Y DESTINO DENTRO DE LA ZONA)
trip_stats = pd.read_parquet('data/trip_stats_filtered.parquet')
total_viajes = len(trip_stats)

# Filtrar: origen Y destino dentro del bounding box
trip_stats_region = trip_stats[
    (trip_stats['lat_inicio'] >= REGION_LAT_MIN) &
    (trip_stats['lat_inicio'] <= REGION_LAT_MAX) &
    (trip_stats['lon_inicio'] >= REGION_LON_MIN) &
    (trip_stats['lon_inicio'] <= REGION_LON_MAX) &
    (trip_stats['lat_fin'] >= REGION_LAT_MIN) &
    (trip_stats['lat_fin'] <= REGION_LAT_MAX) &
    (trip_stats['lon_fin'] >= REGION_LON_MIN) &
    (trip_stats['lon_fin'] <= REGION_LON_MAX)
]

viajes_region = len(trip_stats_region)
trips_validos = set(trip_stats_region['trip_id'])

print(f"\n  Viajes totales:                {total_viajes:,}")
print(f"  Viajes en la región:           {viajes_region:,}")
print(f"  Viajes eliminados:             {total_viajes - viajes_region:,}")
print(f"  Buques únicos en la región:    {trip_stats_region['mmsi'].nunique():,}")

# Estadísticas de viajes en la región
print(f"\nESTADÍSTICAS DE VIAJES EN LA REGIÓN:")
print(trip_stats_region[['n_pings', 'duracion_horas', 'sog_mean', 'sog_max']].describe().round(2))

# Distribución de duración
bins = [24, 48, 72, 168, 336, 720, float('inf')]
labels = ['1-2 días', '2-3 días', '3-7 días', '1-2 sem', '2-4 sem', '>4 sem']
trip_stats_region = trip_stats_region.copy()
trip_stats_region['rango_duracion'] = pd.cut(
    trip_stats_region['duracion_horas'], bins=bins, labels=labels
)
print(f"\nDISTRIBUCIÓN DE DURACIÓN:")
print(trip_stats_region['rango_duracion'].value_counts().sort_index().to_string())

# Guardar trip_stats de la región
trip_stats_region.to_parquet('data/trip_stats_region.parquet', index=False)

# PROPAGAR FILTRO A LOS LOGS (mes a mes)
print(f"PROPAGANDO FILTRO GEOGRÁFICO A LOGS...")

total_pings_entrada = 0
total_pings_salida = 0

for mes in range(1, 13):
    ruta = f'data/logs_final_{mes:02d}.parquet'
    df = pd.read_parquet(ruta)
    pings_entrada = len(df)
    
    # Filtrar solo pings de viajes en la región
    df = df[df['trip_id'].isin(trips_validos)]
    
    # Filtro adicional: eliminar pings que estén fuera del bounding box
    # (un viaje puede tener origen/destino en la zona pero algún ping fuera)
    df = df[
        (df['LAT'] >= REGION_LAT_MIN) & (df['LAT'] <= REGION_LAT_MAX) &
        (df['LON'] >= REGION_LON_MIN) & (df['LON'] <= REGION_LON_MAX)
    ]
    
    pings_salida = len(df)
    
    df.to_parquet(f'data/logs_region_{mes:02d}.parquet', index=False)
    
    total_pings_entrada += pings_entrada
    total_pings_salida += pings_salida
    
    print(f"  Mes {mes:02d}: {pings_entrada:,} → {pings_salida:,} pings")
    
    del df
    gc.collect()

# REPORTE FINAL
print(f"REPORTE FINAL - DATASET REGIONAL")
print(f"  Región: Golfo México + Costa Este + Caribe")
print(f"  Bounding Box: LAT [{REGION_LAT_MIN}, {REGION_LAT_MAX}] | LON [{REGION_LON_MIN}, {REGION_LON_MAX}]")
print(f"  Viajes:              {viajes_region:,}")
print(f"  Buques únicos:       {trip_stats_region['mmsi'].nunique():,}")
print(f"  Pings entrada:       {total_pings_entrada:,}")
print(f"  Pings finales:       {total_pings_salida:,}")
print(f"  Retención de pings:  {total_pings_salida/total_pings_entrada*100:.2f}%")

print(f"\nBOUNDING BOX PARA COPERNICUS:")
print(f"  LAT: [{REGION_LAT_MIN}, {REGION_LAT_MAX}]")
print(f"  LON: [{REGION_LON_MIN}, {REGION_LON_MAX}]")
print(f"  Periodo: 2024-01-01 a 2024-12-31")
print(f"  Variables sugeridas:")
print(f"    - Altura significante de olas (VHM0)")
print(f"    - Periodo medio de olas (VTM10)")
print(f"    - Dirección media de olas (VMDR)")
print(f"    - Velocidad del viento U/V a 10m")
print(f"    - Corrientes superficiales U/V")

print(f"\nArchivos generados:")
print(f"  data/trip_stats_region.parquet")
print(f"  data/logs_region_01.parquet ... data/logs_region_12.parquet")