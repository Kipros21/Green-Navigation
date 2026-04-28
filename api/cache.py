"""
Cliente Redis para caché de rutas.

Cachea los resultados de optimización para evitar recalcular A* 
cuando se pide la misma ruta dentro de la ventana de TTL.
"""

import hashlib
import json
import os
import logging
from typing import Optional

try:
    import redis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False

logger = logging.getLogger(__name__)

REDIS_HOST = os.getenv("REDIS_HOST", "redis")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
REDIS_PASSWORD = os.getenv("REDIS_PASSWORD", "") or None
REDIS_TTL = int(os.getenv("REDIS_TTL", "3600"))  # 1 hora


class RouteCache:
    """
    Cache de rutas con graceful degradation.
    Si Redis no está disponible, el sistema funciona sin cache.
    """

    def __init__(self):
        self.client = None
        self.enabled = False

        if not REDIS_AVAILABLE:
            logger.warning("redis-py no instalado — cache deshabilitado")
            return

        try:
            self.client = redis.Redis(
                host=REDIS_HOST,
                port=REDIS_PORT,
                password=REDIS_PASSWORD,
                decode_responses=True,
                socket_connect_timeout=2,
                socket_timeout=2,
            )
            self.client.ping()
            self.enabled = True
            logger.info(f"Redis conectado en {REDIS_HOST}:{REDIS_PORT}")
        except Exception as e:
            logger.warning(f"Redis no disponible: {e} — cache deshabilitado")
            self.enabled = False

    def _make_key(self, request_dict: dict) -> str:
        """Genera una key determinística a partir de los parámetros."""
        # Solo usa los parámetros que afectan el resultado
        relevant = {
            k: request_dict.get(k) for k in [
                "origin_lat", "origin_lon", "dest_lat", "dest_lon",
                "ship_length", "ship_width", "ship_draft", "is_tanker",
                "month", "day", "weight_fuel", "weight_time",
            ]
        }
        canonical = json.dumps(relevant, sort_keys=True)
        hash_str = hashlib.md5(canonical.encode()).hexdigest()
        return f"route:{hash_str}"

    def get(self, request_dict: dict) -> Optional[dict]:
        """Retorna la ruta cacheada si existe, None si no."""
        if not self.enabled:
            return None

        key = self._make_key(request_dict)
        try:
            raw = self.client.get(key)
            if raw:
                logger.info(f"Cache HIT para {key}")
                return json.loads(raw)
            logger.info(f"Cache MISS para {key}")
            return None
        except Exception as e:
            logger.warning(f"Error leyendo cache: {e}")
            return None

    def set(self, request_dict: dict, response: dict, ttl: int = None):
        """Guarda la ruta en cache con el TTL especificado."""
        if not self.enabled:
            return

        key = self._make_key(request_dict)
        ttl = ttl or REDIS_TTL
        try:
            self.client.setex(key, ttl, json.dumps(response))
            logger.info(f"Cache SET para {key} (TTL={ttl}s)")
        except Exception as e:
            logger.warning(f"Error escribiendo cache: {e}")

    def stats(self) -> dict:
        """Retorna estadísticas del cache."""
        if not self.enabled:
            return {"enabled": False}

        try:
            info = self.client.info("stats")
            keys_count = self.client.dbsize()
            return {
                "enabled": True,
                "keys": keys_count,
                "hits": info.get("keyspace_hits", 0),
                "misses": info.get("keyspace_misses", 0),
                "host": REDIS_HOST,
                "port": REDIS_PORT,
            }
        except Exception as e:
            return {"enabled": True, "error": str(e)}

    def clear(self):
        """Borra todas las rutas cacheadas."""
        if not self.enabled:
            return 0
        try:
            keys = self.client.keys("route:*")
            if keys:
                self.client.delete(*keys)
            return len(keys)
        except Exception as e:
            logger.warning(f"Error limpiando cache: {e}")
            return 0
