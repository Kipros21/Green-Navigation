import copernicusmarine
import os

# CONFIGURACIÓN GENERAL
# Bounding Box: Golfo México + Costa Este + Caribe
LAT_MIN = 8
LAT_MAX = 52
LON_MIN = -100
LON_MAX = -60

# Periodo
YEAR = 2024

# Directorio de salida
OUTPUT_DIR = "data/copernicus"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# DATASETS A DESCARGAR
# 1. OLAS - Global Ocean Waves Analysis and Forecast
#    Producto: GLOBAL_ANALYSISFORECAST_WAV_001_027
#    Dataset: cmems_mod_glo_wav_anfc_0.083deg_PT3H-i
#    Resolución: ~0.083° (~9km), cada 3 horas
#    Variables: VHM0 (altura significante), VTM10 (periodo medio), VMDR (dirección)

# 2. VIENTO - Global Ocean Wind L4 NRT (blended scatterometer + model)
#    Producto: WIND_GLO_PHY_L4_NRT_012_004
#    Dataset: cmems_obs-wind_glo_phy_nrt_l4_0.125deg_PT1H
#    Resolución: 0.125°, cada 1 hora
#    Variables: eastward_wind, northward_wind

# 3. CORRIENTES - Global Ocean Physics Analysis and Forecast
#    Producto: GLOBAL_ANALYSISFORECAST_PHY_001_024
#    Dataset: cmems_mod_glo_phy-cur_anfc_0.083deg_PT6H-i
#    Resolución: ~0.083°, cada 6 horas
#    Variables: uo (corriente este), vo (corriente norte)

# FUNCIÓN DE DESCARGA POR MES
def descargar_mes(dataset_id, variables, mes, output_filename, depth_min=None, depth_max=None):
    """
    Descarga un subset mensual de un dataset de Copernicus.
    """
    # Definir fechas del mes
    start_date = f"{YEAR}-{mes:02d}-01T00:00:00"
    
    if mes == 12:
        end_date = f"{YEAR + 1}-01-01T00:00:00"
    else:
        end_date = f"{YEAR}-{mes + 1:02d}-01T00:00:00"
    
    output_path = os.path.join(OUTPUT_DIR, output_filename)
    
    # Si el archivo ya existe, saltar
    if os.path.exists(output_path):
        print(f"  Ya existe: {output_filename}, saltando...")
        return
    
    print(f"  Descargando: {output_filename}")
    print(f"    Dataset: {dataset_id}")
    print(f"    Periodo: {start_date} a {end_date}")
    print(f"    Variables: {variables}")
    
    params = dict(
        dataset_id=dataset_id,
        variables=variables,
        minimum_longitude=LON_MIN,
        maximum_longitude=LON_MAX,
        minimum_latitude=LAT_MIN,
        maximum_latitude=LAT_MAX,
        start_datetime=start_date,
        end_datetime=end_date,
        output_directory=OUTPUT_DIR,
        output_filename=output_filename,
        force_download=True,
    )
    
    # Agregar profundidad solo si se especifica (para corrientes)
    if depth_min is not None:
        params['minimum_depth'] = depth_min
    if depth_max is not None:
        params['maximum_depth'] = depth_max
    
    try:
        copernicusmarine.subset(**params)
        print(f"   Descargado: {output_filename}")
    except Exception as e:
        print(f"   Error en {output_filename}: {e}")

# DESCARGA 1: OLAS (VHM0, VTM10, VMDR)
print(f"DESCARGA 1: OLAS (Altura, Periodo, Dirección)")
print(f"Dataset: cmems_mod_glo_wav_anfc_0.083deg_PT3H-i")
print(f"Resolución: ~9km, cada 3 horas")

for mes in range(1, 13):
    descargar_mes(
        dataset_id="cmems_mod_glo_wav_anfc_0.083deg_PT3H-i",
        variables=["VHM0", "VTM10", "VMDR"],
        mes=mes,
        output_filename=f"waves_{YEAR}_{mes:02d}.nc"
    )

# DESCARGA 2: VIENTO (componentes U y V a 10m)
print(f"DESCARGA 2: VIENTO (componentes U/V a 10m)")
print(f"Dataset: cmems_obs-wind_glo_phy_nrt_l4_0.125deg_PT1H")
print(f"Resolución: 0.125°, cada 1 hora")

for mes in range(1, 13):
    descargar_mes(
        dataset_id="cmems_obs-wind_glo_phy_nrt_l4_0.125deg_PT1H",
        variables=["eastward_wind", "northward_wind"],
        mes=mes,
        output_filename=f"wind_{YEAR}_{mes:02d}.nc"
    )

# DESCARGA 3: CORRIENTES SUPERFICIALES (componentes U y V)
print(f"DESCARGA 3: CORRIENTES SUPERFICIALES (componentes U/V)")
print(f"Dataset: cmems_mod_glo_phy-cur_anfc_0.083deg_PT6H-i")
print(f"Resolución: ~9km, cada 6 horas")

for mes in range(1, 13):
    descargar_mes(
        dataset_id="cmems_mod_glo_phy-cur_anfc_0.083deg_PT6H-i",
        variables=["uo", "vo"],
        mes=mes,
        output_filename=f"currents_{YEAR}_{mes:02d}.nc",
        depth_min=0.0,
        depth_max=1.0  # Solo capa superficial
    )

# RESUMEN
print(f"RESUMEN DE DESCARGAS")

archivos = os.listdir(OUTPUT_DIR)
nc_files = sorted([f for f in archivos if f.endswith('.nc')])

waves_files = [f for f in nc_files if f.startswith('waves_')]
wind_files = [f for f in nc_files if f.startswith('wind_')]
current_files = [f for f in nc_files if f.startswith('currents_')]

print(f"  Archivos de olas:       {len(waves_files)}/12")
print(f"  Archivos de viento:     {len(wind_files)}/12")
print(f"  Archivos de corrientes: {len(current_files)}/12")

# Tamaño total
total_size = sum(
    os.path.getsize(os.path.join(OUTPUT_DIR, f)) 
    for f in nc_files
) / 1e9
print(f"  Tamaño total:           {total_size:.2f} GB")

if len(nc_files) == 36:
    print(f"\n  Todas las descargas completadas exitosamente!")
else:
    print(f"\n  Faltan {36 - len(nc_files)} archivos. Revisa los errores arriba.")
    print(f"    Puedes re-ejecutar el script, los archivos existentes se saltan.")

print(f"\nArchivos guardados en: {OUTPUT_DIR}/")