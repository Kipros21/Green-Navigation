FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    cron && rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN pip install --no-cache-dir \
    copernicusmarine \
    xarray \
    netCDF4 \
    python-dotenv \
    requests

COPY deploy/climate-updater/download_forecast.py .
COPY deploy/climate-updater/entrypoint.sh .
RUN chmod +x entrypoint.sh

VOLUME ["/data/copernicus"]

CMD ["./entrypoint.sh"]