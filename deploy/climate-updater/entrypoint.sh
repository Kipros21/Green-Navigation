#!/bin/bash
set -e

echo "══════════════════════════════════════════"
echo "  CLIMATE UPDATER — startup"
echo "══════════════════════════════════════════"

# Validar credenciales
if [ -z "$COPERNICUS_USER" ] || [ -z "$COPERNICUS_PASS" ]; then
    echo "❌ COPERNICUS_USER y COPERNICUS_PASS son requeridos"
    exit 1
fi

# Login a Copernicus (forzando overwrite)
echo "Login Copernicus..."
copernicusmarine login \
    --username "$COPERNICUS_USER" \
    --password "$COPERNICUS_PASS" \
    --force-overwrite || {
    echo "⚠️  Login retornó error, continuando (puede ya estar logueado)"
}
echo "✅ Login completado"

mkdir -p /data/copernicus/forecast

# Variables de entorno para cron
CRON_LOG="/var/log/climate_updater.log"
touch "$CRON_LOG"
env | grep -E '^(COPERNICUS_|OPTIMIZER_|PATH=)' > /etc/environment

# Cron: cada 6 horas
echo "0 */6 * * * cd /app && /usr/local/bin/python download_forecast.py >> $CRON_LOG 2>&1" | crontab -

# Correr la descarga inicial
echo ""
echo "Descarga inicial..."
python download_forecast.py 2>&1 | tee -a "$CRON_LOG" || true

echo ""
echo "Cron activo (próxima ejecución en ~6h)"
echo "Logs en: $CRON_LOG"
echo "══════════════════════════════════════════"

# Tail del log + cron en foreground
tail -F "$CRON_LOG" &
exec cron -f