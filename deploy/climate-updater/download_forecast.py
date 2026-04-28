"""
Climate Updater — Descarga forecast Copernicus cada 6 horas.
Diseñado para correr dentro de un contenedor con cron.
"""

import os
import glob
import logging
import sys
from datetime import datetime, timedelta

import requests

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# =============================================================================
# CONFIGURACIÓN
# =============================================================================
OUTPUT_DIR = "/data/copernicus/forecast"

# Bounding box del proyecto
LAT_MIN, LAT_MAX = 8, 52
LON_MIN, LON_MAX = -100, -60

# Forecast: 10 días hacia adelante
FORECAST_DAYS = 10

# Datasets a descargar (3 fuentes como en el pipeline original)
DATASETS = [
    {
        "name": "waves",
        "dataset_id": "cmems_mod_glo_wav_anfc_0.083deg_PT3H-i",
        "variables": ["VHM0", "VTM10", "VMDR"],
    },
    {
        "name": "currents",
        "dataset_id": "cmems_mod_glo_phy-cur_anfc_0.083deg_PT6H-i",
        "variables": ["uo", "vo"],
    },
]

CLEANUP_HOURS = 48
OPTIMIZER_URL = os.getenv("OPTIMIZER_RELOAD_URL", "http://optimizer:8001/api/v1/reload-climate")


def download_dataset(dataset, start, end):
    """Descarga un dataset de Copernicus."""
    try:
        import copernicusmarine
    except ImportError:
        logger.error("copernicusmarine no instalado")
        return None

    name = dataset["name"]
    timestamp = start.strftime("%Y%m%d_%H")
    output_file = os.path.join(OUTPUT_DIR, f"{name}_forecast_{timestamp}.nc")

    if os.path.exists(output_file):
        logger.info(f"  {name}: ya existe, skip")
        return output_file

    logger.info(f"  {name}: descargando {dataset['dataset_id']}")
    logger.info(f"    {start.isoformat()} → {end.isoformat()}")

    try:
        copernicusmarine.subset(
            dataset_id=dataset["dataset_id"],
            variables=dataset["variables"],
            minimum_longitude=LON_MIN, maximum_longitude=LON_MAX,
            minimum_latitude=LAT_MIN, maximum_latitude=LAT_MAX,
            start_datetime=start.strftime("%Y-%m-%dT%H:%M:%S"),
            end_datetime=end.strftime("%Y-%m-%dT%H:%M:%S"),
            minimum_depth=0, maximum_depth=1,
            output_filename=os.path.basename(output_file),
            output_directory=OUTPUT_DIR,
            force_download=True,
        )
        size_mb = os.path.getsize(output_file) / 1e6
        logger.info(f"  {name}: ✅ descargado ({size_mb:.1f} MB)")
        return output_file
    except Exception as e:
        logger.error(f"  {name}: ❌ falló — {e}")
        return None


def cleanup_old_forecasts():
    """Elimina forecasts más viejos que CLEANUP_HOURS."""
    cutoff = datetime.utcnow() - timedelta(hours=CLEANUP_HOURS)
    removed = 0
    for f in glob.glob(os.path.join(OUTPUT_DIR, "*_forecast_*.nc")):
        try:
            mtime = datetime.utcfromtimestamp(os.path.getmtime(f))
            if mtime < cutoff:
                os.remove(f)
                removed += 1
        except Exception:
            pass
    if removed:
        logger.info(f"Cleanup: removidos {removed} forecasts antiguos")


def notify_optimizer():
    """Avisa al optimizer que recargue los datos climáticos."""
    try:
        resp = requests.post(OPTIMIZER_URL, timeout=10)
        if resp.status_code == 200:
            logger.info("✅ Optimizer notificado")
        else:
            logger.warning(f"Optimizer retornó {resp.status_code}")
    except requests.exceptions.ConnectionError:
        logger.warning("Optimizer no alcanzable")
    except Exception as e:
        logger.warning(f"Notificación falló: {e}")


def main():
    logger.info("=" * 60)
    logger.info("CLIMATE UPDATER")
    logger.info("=" * 60)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    now = datetime.utcnow()
    start = now.replace(minute=0, second=0, microsecond=0)
    end = start + timedelta(days=FORECAST_DAYS)

    logger.info(f"Ventana: {start.isoformat()} → {end.isoformat()}")
    logger.info(f"Región: LAT [{LAT_MIN},{LAT_MAX}] LON [{LON_MIN},{LON_MAX}]")

    success = 0
    for ds in DATASETS:
        if download_dataset(ds, start, end):
            success += 1

    logger.info(f"Descargas: {success}/{len(DATASETS)}")

    cleanup_old_forecasts()

    if success > 0:
        notify_optimizer()

    logger.info("Done.")
    sys.exit(0 if success == len(DATASETS) else 1)


if __name__ == "__main__":
    main()
