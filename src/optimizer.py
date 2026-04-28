"""
Motor de optimización de rutas marítimas (A*).
"""

import numpy as np
import pandas as pd
from heapq import heappush, heappop

from src.navigation import haversine_nm, bearing
from src.fuel import estimar_desplazamiento, estimar_consumo_horario, estimar_co2
from src.prediction import predecir_velocidad


def optimizar_ruta(
    model,
    features_list,
    origen,
    destino,
    buque,
    timestamp,
    ds_waves,
    ds_wind,
    ds_currents,
    sea_mask=None,
    resolucion=1.0,
    w_fuel=0.7,
    w_time=0.3,
    max_nodos=3000,
    margen=3.0,
):
    """
    Encuentra la ruta óptima usando A* con función de costo basada en ML.
    
    Args:
        model: Modelo XGBoost cargado
        features_list: Lista ordenada de nombres de features
        origen: Tupla (lat, lon) del puerto de origen
        destino: Tupla (lat, lon) del puerto de destino
        buque: Dict con Length, Width, Draft, is_tanker
        timestamp: String ISO o datetime de salida
        ds_waves, ds_wind, ds_currents: Datasets xarray de Copernicus
        sea_mask: Dict {(lat,lon): bool} — True=mar, False=tierra. None=sin filtro
        resolucion: Grados entre nodos del grafo (default 1.0)
        w_fuel: Peso del combustible en función de costo [0,1]
        w_time: Peso del tiempo en función de costo [0,1]
        max_nodos: Máximo de nodos a explorar antes de abortar
        margen: Grados de margen alrededor de la ruta para el grafo
    
    Returns:
        Dict con path, distancia, fuel, CO2, tiempo, detalles por segmento.
        None si no se encontró ruta.
    """
    # --- Construir grilla de nodos ---
    lat_range = sorted([origen[0], destino[0]])
    lon_range = sorted([origen[1], destino[1]])

    lats = np.arange(lat_range[0] - margen, lat_range[1] + margen + resolucion, resolucion)
    lons = np.arange(lon_range[0] - margen, lon_range[1] + margen + resolucion, resolucion)

    nodos_set = set()
    nodos_filtrados = 0
    for la in lats:
        for ln in lons:
            nodo = (round(la, 2), round(ln, 2))
            if sea_mask is not None:
                if sea_mask.get(nodo, False):
                    nodos_set.add(nodo)
                else:
                    nodos_filtrados += 1
            else:
                nodos_set.add(nodo)

    if not nodos_set:
        return None

    # Ajustar origen/destino al nodo más cercano
    origen_adj = min(nodos_set, key=lambda n: haversine_nm(n[0], n[1], origen[0], origen[1]))
    destino_adj = min(nodos_set, key=lambda n: haversine_nm(n[0], n[1], destino[0], destino[1]))

    displacement = estimar_desplazamiento(
        buque["Length"], buque["Width"], buque["Draft"], buque["is_tanker"]
    )

    # --- A* ---
    open_set = [(0, origen_adj)]
    came_from = {}
    g_score = {origen_adj: 0}
    timestamps_map = {origen_adj: pd.Timestamp(timestamp)}
    edge_data = {}

    # Offsets de vecinos (radio 2 en cada dirección → 24 vecinos)
    offsets = [
        (di * resolucion, dj * resolucion)
        for di in range(-2, 3)
        for dj in range(-2, 3)
        if not (di == 0 and dj == 0)
    ]

    explored = 0
    clima_acum = {"VHM0": [], "wind_speed": [], "current_speed": []}

    while open_set:
        _, current = heappop(open_set)
        explored += 1

        if current == destino_adj:
            break
        if explored > max_nodos:
            break

        curr_time = timestamps_map[current]

        for dlat, dlon in offsets:
            neighbor = (round(current[0] + dlat, 2), round(current[1] + dlon, 2))
            if neighbor not in nodos_set:
                continue

            dist = haversine_nm(current[0], current[1], neighbor[0], neighbor[1])
            hdg = bearing(current[0], current[1], neighbor[0], neighbor[1])

            # Predecir en el punto medio de la arista
            mid_lat = (current[0] + neighbor[0]) / 2
            mid_lon = (current[1] + neighbor[1]) / 2

            sog_pred, clima = predecir_velocidad(
                model, features_list, hdg, mid_lat, mid_lon, curr_time,
                ds_waves, ds_wind, ds_currents, buque,
            )

            tiempo_h = dist / sog_pred
            consumo = estimar_consumo_horario(sog_pred, displacement) * tiempo_h
            costo = w_fuel * consumo + w_time * tiempo_h

            tentative = g_score[current] + costo

            if neighbor not in g_score or tentative < g_score[neighbor]:
                came_from[neighbor] = current
                g_score[neighbor] = tentative
                timestamps_map[neighbor] = curr_time + pd.Timedelta(hours=tiempo_h)
                edge_data[(current, neighbor)] = {
                    "sog": sog_pred,
                    "consumo": consumo,
                    "tiempo": tiempo_h,
                    "dist": dist,
                    "clima": clima,
                }
                # Heurística: distancia ortodrómica al destino (admisible)
                h = haversine_nm(neighbor[0], neighbor[1], destino_adj[0], destino_adj[1]) * 0.01
                heappush(open_set, (tentative + h, neighbor))

    # --- Reconstruir ruta ---
    if destino_adj not in came_from and destino_adj != origen_adj:
        return None

    path = []
    node = destino_adj
    while node in came_from:
        path.append(node)
        node = came_from[node]
    path.append(origen_adj)
    path.reverse()

    # --- Estadísticas de la ruta ---
    total_dist = total_fuel = total_time = 0
    details = []

    for i in range(len(path) - 1):
        key = (path[i], path[i + 1])
        if key in edge_data:
            d = edge_data[key]
            total_dist += d["dist"]
            total_fuel += d["consumo"]
            total_time += d["tiempo"]
            clima_acum["VHM0"].append(d["clima"]["VHM0"])
            clima_acum["wind_speed"].append(d["clima"]["wind_speed"])
            clima_acum["current_speed"].append(d["clima"]["current_speed"])
            details.append({
                "from_lat": path[i][0], "from_lon": path[i][1],
                "to_lat": path[i + 1][0], "to_lon": path[i + 1][1],
                "sog": d["sog"], "consumo_ton": d["consumo"],
                "tiempo_h": d["tiempo"], "dist_nm": d["dist"],
                "VHM0": d["clima"]["VHM0"],
                "wind_speed": d["clima"]["wind_speed"],
                "current_speed": d["clima"]["current_speed"],
            })

    return {
        "path": path,
        "total_distance_nm": total_dist,
        "total_fuel_ton": total_fuel,
        "total_co2_ton": estimar_co2(total_fuel),
        "total_time_hours": total_time,
        "avg_sog": total_dist / total_time if total_time > 0 else 0,
        "avg_VHM0": np.mean(clima_acum["VHM0"]) if clima_acum["VHM0"] else 0,
        "avg_wind": np.mean(clima_acum["wind_speed"]) if clima_acum["wind_speed"] else 0,
        "avg_current": np.mean(clima_acum["current_speed"]) if clima_acum["current_speed"] else 0,
        "details": pd.DataFrame(details),
        "waypoints": len(path),
        "nodos_explorados": explored,
        "nodos_navegables": len(nodos_set),
        "nodos_filtrados": nodos_filtrados,
    }


def estimar_consumo_viaje_real(pings_df, buque):
    """
    Estima el consumo de un viaje real ping a ping usando SOG del AIS.
    """
    displacement = estimar_desplazamiento(
        buque["Length"], buque["Width"], buque["Draft"], buque["is_tanker"]
    )

    pings = pings_df.sort_values("BaseDateTime").reset_index(drop=True)

    total_dist = total_fuel = total_time = 0

    for i in range(len(pings) - 1):
        p1 = pings.iloc[i]
        p2 = pings.iloc[i + 1]

        dist = haversine_nm(p1["LAT"], p1["LON"], p2["LAT"], p2["LON"])
        dt = (p2["BaseDateTime"] - p1["BaseDateTime"]).total_seconds() / 3600
        if dt <= 0:
            continue

        sog_real = (p1["SOG"] + p2["SOG"]) / 2
        if sog_real < 0.5:
            continue

        consumo_seg = estimar_consumo_horario(sog_real, displacement) * dt

        total_dist += dist
        total_fuel += consumo_seg
        total_time += dt

    return {
        "dist_real_nm": total_dist,
        "fuel_real_ton": total_fuel,
        "co2_real_ton": estimar_co2(total_fuel),
        "time_real_hours": total_time,
        "avg_sog_real": total_dist / total_time if total_time > 0 else 0,
    }
