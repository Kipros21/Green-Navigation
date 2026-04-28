import pandas as pd
import numpy as np

# CARGA DE DATOS - Ships (12 meses)
ships_list = []
for i in range(1, 13):
    ruta = f'data/2024_NOAA_AIS_ships_{i:02d}.parquet'
    ships_list.append(pd.read_parquet(ruta))

ships = pd.concat(ships_list, ignore_index=True)

# Registro inicial
total_inicial = len(ships)
print(f"{'='*60}")
print(f"TOTAL INICIAL: {total_inicial:,} registros")
print(f"{'='*60}")

# PASO 1 — Deduplicar por MMSI (quedarse con el más reciente)
ships['BaseDateTime'] = pd.to_datetime(ships['BaseDateTime'])
ships = ships.sort_values('BaseDateTime', ascending=False)
ships = ships.drop_duplicates(subset='MMSI', keep='first')

post_dedup = len(ships)
print(f"\nPASO 1 - Deduplicación por MMSI:")
print(f"  Registros eliminados: {total_inicial - post_dedup:,}")
print(f"  Registros restantes:  {post_dedup:,}")

# PASO 2 — Filtrar solo cargueros y tanqueros (VesselType 70-74, 80-84)
vessel_types_validos = [70, 71, 72, 73, 74, 80, 81, 82, 83, 84]
ships = ships[ships['VesselType'].isin(vessel_types_validos)]

post_vessel = len(ships)
print(f"\nPASO 2 - Filtro VesselType (cargueros/tanqueros):")
print(f"  Registros eliminados: {post_dedup - post_vessel:,}")
print(f"  Registros restantes:  {post_vessel:,}")
print(f"\n  Distribución por VesselType:")
print(ships['VesselType'].value_counts().sort_index().to_string())

# PASO 3 — Validar MMSI (9 dígitos, rango 200000000 - 799999999)
ships = ships[
    (ships['MMSI'] >= 200_000_000) &
    (ships['MMSI'] <= 799_999_999)
]

post_mmsi = len(ships)
print(f"\nPASO 3 - Validación MMSI (9 dígitos, rango válido):")
print(f"  Registros eliminados: {post_vessel - post_mmsi:,}")
print(f"  Registros restantes:  {post_mmsi:,}")

# PASO 4 — Validar IMO

# 4a. Eliminar IMO nulos, "Unknown" y patrones dummy
ships = ships[ships['IMO'].notna()]
ships = ships[ships['IMO'] != '<Unknown>']
ships = ships[ships['IMO'] != 'Unknown']

# Eliminar IMOs dummy (IMO0000000 a IMO0000009)
ships = ships[~ships['IMO'].str.match(r'^IMO000000\d$', na=False)]

# 4b. Validar formato IMO (7 dígitos después de "IMO")
ships = ships[ships['IMO'].str.match(r'^IMO\d{7}$', na=False)]

# 4c. Validar check digit del IMO
def validar_imo_check_digit(imo_str):
    """
    El check digit del IMO se calcula así:
    - Se toman los primeros 6 dígitos del número (posiciones 1-6)
    - Se multiplican por 7, 6, 5, 4, 3, 2 respectivamente
    - Se suman los productos
    - El último dígito de la suma debe coincidir con el 7mo dígito
    """
    try:
        digitos = imo_str.replace('IMO', '')
        if len(digitos) != 7:
            return False
        pesos = [7, 6, 5, 4, 3, 2]
        suma = sum(int(digitos[i]) * pesos[i] for i in range(6))
        return (suma % 10) == int(digitos[6])
    except (ValueError, IndexError):
        return False

ships = ships[ships['IMO'].apply(validar_imo_check_digit)]

post_imo = len(ships)
print(f"\nPASO 4 - Validación IMO (formato + check digit):")
print(f"  Registros eliminados: {post_mmsi - post_imo:,}")
print(f"  Registros restantes:  {post_imo:,}")

# PASO 5 — Validar dimensiones físicas

# 5a. Length y Width deben ser mayores a 0, y Length > Width
ships = ships[
    (ships['Length'] > 0) &
    (ships['Width'] > 0) &
    (ships['Length'] > ships['Width'])
]

# 5b. Rangos razonables para cargueros/tanqueros
ships = ships[
    (ships['Length'] >= 50) & (ships['Length'] <= 400) &
    (ships['Width'] >= 10) & (ships['Width'] <= 65)
]

# 5c. Draft: marcar como NaN si es 0 o fuera de rango, pero NO eliminar
ships['Draft'] = ships['Draft'].apply(
    lambda x: x if (3 <= x <= 25) else np.nan
)

post_dim = len(ships)
print(f"\nPASO 5 - Validación dimensiones físicas:")
print(f"  Registros eliminados: {post_mmsi - post_dim:,}")
print(f"  Registros restantes:  {post_dim:,}")

draft_nulos = ships['Draft'].isna().sum()
draft_validos = ships['Draft'].notna().sum()
print(f"\n  Draft válido (3-25m): {draft_validos:,}")
print(f"  Draft marcado NaN:    {draft_nulos:,} ({draft_nulos/post_dim*100:.1f}%)")

# PASO 6 — Reporte final de calidad
print(f"REPORTE FINAL DE CALIDAD - SHIPS")
print(f"  Total inicial:              {total_inicial:,}")
print(f"  Post deduplicación:         {post_dedup:,} (-{total_inicial - post_dedup:,})")
print(f"  Post filtro VesselType:     {post_vessel:,} (-{post_dedup - post_vessel:,})")
print(f"  Post validación MMSI:       {post_mmsi:,} (-{post_vessel - post_mmsi:,})")
print(f"  Post validación IMO:        {post_imo:,} (-{post_mmsi - post_imo:,})")
print(f"  Post validación dimensiones:{post_dim:,} (-{post_imo - post_dim:,})")
print(f"  DATASET FINAL:              {post_dim:,} buques únicos")
print(f"  Tasa de retención:          {post_dim/post_dedup*100:.1f}% (de únicos)")

# Estadísticas descriptivas del dataset final
print(f"\nESTADÍSTICAS DEL DATASET FINAL:")
print(ships[['Length', 'Width', 'Draft', 'VesselType']].describe().round(2))

print(f"\nDistribución final por VesselType:")
print(ships['VesselType'].value_counts().sort_index().to_string())

# GUARDAR DATASET LIMPIO
ships.to_parquet('data/ships_clean.parquet', index=False)
print(f"\nDataset limpio guardado en: data/ships_clean.parquet")