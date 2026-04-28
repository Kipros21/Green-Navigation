import pandas as pd
import numpy as np
import gc
import time

# CONFIGURACIÓN
ENRICHED_DIR = "data"
OUTPUT_DIR = "data"
YEAR = 2024

# CARGAR DATOS DE BUQUES
print(f"FEATURE ENGINEERING - MODELO BASE")

ships = pd.read_parquet('data/ships_clean.parquet')
# Quedarnos solo con las columnas relevantes para el modelo
ships_features = ships[['MMSI', 'VesselType', 'Length', 'Width', 'Draft']].copy()

# Crear feature de ratio eslora/manga
ships_features['length_width_ratio'] = ships_features['Length'] / ships_features['Width']

print(f"Buques cargados: {len(ships_features):,}")
print(f"  Con Draft válido: {ships_features['Draft'].notna().sum():,}")
print(f"  Sin Draft (NaN):  {ships_features['Draft'].isna().sum():,}")

# FUNCIONES DE FEATURE ENGINEERING

def calcular_angulo_relativo(heading, direccion_clima):
    """
    Calcula el ángulo relativo entre el rumbo del buque y la dirección
    de olas/viento/corrientes.
    
    Resultado: 0° = de frente (proa), 180° = por popa
    Rango: [0, 180]
    """
    diff = np.abs(heading - direccion_clima)
    diff = np.where(diff > 180, 360 - diff, diff)
    return diff


def componentes_a_direccion(u, v):
    """
    Convierte componentes U/V a dirección meteorológica (de donde viene).
    U = componente este, V = componente norte.
    Resultado en grados [0, 360].
    """
    # Dirección "hacia donde va" el viento/corriente
    dir_hacia = (np.degrees(np.arctan2(u, v)) + 360) % 360
    # Convertir a "de donde viene" (convención meteorológica)
    dir_desde = (dir_hacia + 180) % 360
    return dir_desde


def calcular_magnitud(u, v):
    """Calcula la magnitud a partir de componentes U/V."""
    return np.sqrt(u**2 + v**2)


def crear_features(df):
    """
    Crea todas las features derivadas para un DataFrame de pings enriquecidos.
    """
    # ------------------------------------------------------------------
    # 1. Magnitud del viento y corrientes
    # ------------------------------------------------------------------
    df['wind_speed'] = calcular_magnitud(df['wind_u'], df['wind_v'])
    df['current_speed'] = calcular_magnitud(df['current_u'], df['current_v'])
    
    # ------------------------------------------------------------------
    # 2. Dirección del viento y corrientes (desde componentes U/V)
    # ------------------------------------------------------------------
    df['wind_dir'] = componentes_a_direccion(df['wind_u'], df['wind_v'])
    df['current_dir'] = componentes_a_direccion(df['current_u'], df['current_v'])
    
    # ------------------------------------------------------------------
    # 3. Ángulos relativos (requieren Heading válido)
    # ------------------------------------------------------------------
    mask_heading = df['Heading'].notna()
    
    # Ángulo relativo buque-olas
    mask_olas = mask_heading & df['VMDR'].notna()
    df.loc[mask_olas, 'wave_rel_angle'] = calcular_angulo_relativo(
        df.loc[mask_olas, 'Heading'], df.loc[mask_olas, 'VMDR']
    )
    
    # Ángulo relativo buque-viento
    mask_viento = mask_heading & df['wind_dir'].notna()
    df.loc[mask_viento, 'wind_rel_angle'] = calcular_angulo_relativo(
        df.loc[mask_viento, 'Heading'], df.loc[mask_viento, 'wind_dir']
    )
    
    # Ángulo relativo buque-corriente
    mask_corriente = mask_heading & df['current_dir'].notna()
    df.loc[mask_corriente, 'current_rel_angle'] = calcular_angulo_relativo(
        df.loc[mask_corriente, 'Heading'], df.loc[mask_corriente, 'current_dir']
    )
    
    # ------------------------------------------------------------------
    # 4. Componentes proyectadas (efecto real sobre el buque)
    # ------------------------------------------------------------------
    # Viento efectivo: componente en la dirección del buque
    # Positivo = viento en contra (proa), Negativo = viento a favor (popa)
    df.loc[mask_viento, 'wind_head_component'] = (
        df.loc[mask_viento, 'wind_speed'] * 
        np.cos(np.radians(df.loc[mask_viento, 'wind_rel_angle']))
    )
    
    # Corriente efectiva: componente en la dirección del buque
    df.loc[mask_corriente, 'current_head_component'] = (
        df.loc[mask_corriente, 'current_speed'] * 
        np.cos(np.radians(df.loc[mask_corriente, 'current_rel_angle']))
    )
    
    # ------------------------------------------------------------------
    # 5. Clasificación de tipo de buque (carguero vs tanquero)
    # ------------------------------------------------------------------
    df['is_tanker'] = (df['VesselType'] >= 80).astype(int)
    
    return df

# PROCESAMIENTO MES A MES
reporte_mensual = []

print(f"\n{'='*70}")
print(f"PROCESAMIENTO MES A MES")
print(f"{'='*70}")

for mes in range(1, 13):
    inicio = time.time()
    
    print(f"\n--- Mes {mes:02d} ---")
    
    # Cargar pings enriquecidos
    df = pd.read_parquet(f'{ENRICHED_DIR}/logs_enriched_{mes:02d}.parquet')
    total_pings = len(df)
    print(f"  Pings cargados: {total_pings:,}")
    
    # Join con datos del buque
    df = df.merge(ships_features, on='MMSI', how='left')
    
    # Crear features
    df = crear_features(df)
    
    # ------------------------------------------------------------------
    # Filtrar pings con datos climáticos completos (para modelo)
    # ------------------------------------------------------------------
    # Columnas climáticas esenciales (sin corrientes porque tienen más NaN)
    cols_esenciales = ['VHM0', 'VTM10', 'wind_speed', 'wind_rel_angle', 
                       'wave_rel_angle', 'Heading', 'Length', 'Width']
    
    df_completo = df.dropna(subset=cols_esenciales)
    pings_completos = len(df_completo)
    
    # ------------------------------------------------------------------
    # Guardar ambas versiones
    # ------------------------------------------------------------------
    # Versión completa (todos los pings con features)
    df.to_parquet(f'{OUTPUT_DIR}/logs_features_{mes:02d}.parquet', index=False)
    
    # Versión solo pings completos (para modelo)
    df_completo.to_parquet(f'{OUTPUT_DIR}/logs_model_{mes:02d}.parquet', index=False)
    
    elapsed = time.time() - inicio
    
    reporte = {
        'mes': mes,
        'total_pings': total_pings,
        'pings_completos': pings_completos,
        'retencion_pct': round(pings_completos / total_pings * 100, 2),
        'tiempo_seg': round(elapsed, 1)
    }
    reporte_mensual.append(reporte)
    
    print(f"  Pings con datos completos: {pings_completos:,} ({reporte['retencion_pct']}%)")
    print(f"  Tiempo: {elapsed:.1f}s")
    
    del df, df_completo
    gc.collect()

# REPORTE FINAL
df_rep = pd.DataFrame(reporte_mensual)
total_pings = df_rep['total_pings'].sum()
total_completos = df_rep['pings_completos'].sum()

print(f"REPORTE FINAL - FEATURE ENGINEERING")
print(f"  Total pings:              {total_pings:,}")
print(f"  Pings para modelo:        {total_completos:,}")
print(f"  Retención global:         {total_completos/total_pings*100:.2f}%")

print(f"\nRESUMEN POR MES:")
print(df_rep[['mes', 'total_pings', 'pings_completos', 'retencion_pct']].to_string(index=False))

# ESTADÍSTICAS DEL DATASET PARA MODELO (muestra mes 01)
print(f"\nESTADÍSTICAS DATASET MODELO (mes 01):")
muestra = pd.read_parquet(f'{OUTPUT_DIR}/logs_model_01.parquet')

# Features para el modelo
features_modelo = [
    'SOG',              # Variable objetivo
    'VHM0',             # Altura de olas
    'VTM10',            # Periodo de olas
    'wind_speed',       # Velocidad del viento
    'current_speed',    # Velocidad de corriente
    'wave_rel_angle',   # Ángulo relativo olas
    'wind_rel_angle',   # Ángulo relativo viento
    'current_rel_angle',# Ángulo relativo corriente
    'wind_head_component',   # Viento proyectado
    'current_head_component',# Corriente proyectada
    'Length',           # Eslora
    'Width',            # Manga
    'Draft',            # Calado
    'length_width_ratio',# Ratio eslora/manga
    'is_tanker'         # Tipo (0=carguero, 1=tanquero)
]

# Solo mostrar las que existen en la muestra
cols_disponibles = [c for c in features_modelo if c in muestra.columns]
print(muestra[cols_disponibles].describe().round(3))

print(f"\nColumnas del dataset modelo:")
print(list(muestra.columns))

print(f"\nBuques únicos en enero (modelo): {muestra['MMSI'].nunique():,}")
print(f"Viajes únicos en enero (modelo): {muestra['trip_id'].nunique():,}")

del muestra
gc.collect()

# Guardar reporte
df_rep.to_csv(f'{OUTPUT_DIR}/feature_engineering_reporte.csv', index=False)
print(f"\nArchivos generados:")
print(f"  data/logs_features_01..12.parquet (todos los pings + features)")
print(f"  data/logs_model_01..12.parquet (solo pings completos para modelo)")