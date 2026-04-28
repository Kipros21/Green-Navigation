"""
Carga y gestión de datos climáticos de Copernicus.
"""

import xarray as xr
import os
import glob


def cargar_clima_mes(mes, data_dir="data/copernicus"):
    """
    Carga los 3 datasets de Copernicus para un mes dado (datos históricos 2024).
    """
    ds_waves = xr.open_dataset(os.path.join(data_dir, f"waves_2024_{mes:02d}.nc"))
    ds_wind = xr.open_dataset(os.path.join(data_dir, f"wind_2024_{mes:02d}.nc"))
    ds_currents = xr.open_dataset(
        os.path.join(data_dir, f"currents_2024_{mes:02d}.nc")
    ).squeeze("depth", drop=True)

    return ds_waves, ds_wind, ds_currents


def cerrar_clima(ds_waves, ds_wind, ds_currents):
    """Cierra los 3 datasets para liberar memoria."""
    ds_waves.close()
    ds_wind.close()
    ds_currents.close()


def cargar_clima_forecast(data_dir="data/copernicus/forecast"):
    """
    Carga el forecast más reciente (para producción).
    """
    waves_files = sorted(glob.glob(os.path.join(data_dir, "waves_forecast_*.nc")))
    wind_files = sorted(glob.glob(os.path.join(data_dir, "wind_forecast_*.nc")))
    current_files = sorted(glob.glob(os.path.join(data_dir, "currents_forecast_*.nc")))

    if not waves_files or not wind_files or not current_files:
        return None

    ds_waves = xr.open_dataset(waves_files[-1])
    ds_wind = xr.open_dataset(wind_files[-1])
    ds_currents = xr.open_dataset(current_files[-1])

    return ds_waves, ds_wind, ds_currents
