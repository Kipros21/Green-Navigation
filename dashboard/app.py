"""
AI Weather Routing — Dashboard
streamlit run dashboard/app.py
"""

import os
import pickle
import warnings
from datetime import datetime
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import xarray as xr
import folium
from streamlit_folium import st_folium
from src.navigation import haversine_nm, bearing
from src.fuel import estimar_desplazamiento, estimar_consumo_horario, estimar_co2
from src.prediction import predecir_velocidad
from src.climate import cargar_clima_mes
from src.optimizer import optimizar_ruta
from config.ports import PUERTOS_DISPLAY
from config.params import (
    MODEL_PATH, FEATURES_PATH, SEA_MASK_PATH,
    TRIP_STATS_PATH, ROUTING_DIR, COPERNICUS_DIR,
    HFO_PRICE_USD_PER_TON, SOG_REFERENCIA,
)

warnings.filterwarnings("ignore")

# CONFIG
st.set_page_config(
    page_title="AI Weather Routing",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded"
)

# PALETA
DEEP_NAVY = "#06111f"; NAVY = "#0b1a30"; NAVY_MID = "#0d2847"
TEAL = "#26a69a"; TEAL_LIGHT = "#80cbc4"; TEAL_ICE = "#e0f7fa"
AMBER = "#ffb74d"; RED_SOFT = "#ef5350"; GREEN_SOFT = "#66bb6a"

st.markdown(f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');
    .stApp {{ font-family: 'Inter', sans-serif; background-color: {DEEP_NAVY}; }}
    .hero {{
        background: linear-gradient(135deg, #06111f 0%, #0b1a30 40%, #0f3d52 100%);
        padding: 2.2rem 2.8rem; border-radius: 20px; margin-bottom: 1.8rem;
        border: 1px solid rgba(38,166,154,0.15); position: relative; overflow: hidden;
    }}
    .hero::before {{
        content: ''; position: absolute; top: -50%; right: -20%;
        width: 400px; height: 400px;
        background: radial-gradient(circle, rgba(38,166,154,0.08) 0%, transparent 70%);
        border-radius: 50%;
    }}
    .hero h1 {{ color: {TEAL_ICE}; font-size: 2rem; font-weight: 800; margin: 0; letter-spacing: -0.8px; position: relative; }}
    .hero .subtitle {{ color: {TEAL_LIGHT}; font-size: 0.95rem; margin: 0.4rem 0 0 0; font-weight: 400; position: relative; }}
    .hero .badge {{
        display: inline-block; background: rgba(38,166,154,0.15); color: {TEAL};
        padding: 0.25rem 0.75rem; border-radius: 20px; font-size: 0.7rem; font-weight: 600;
        text-transform: uppercase; letter-spacing: 1.5px; margin-bottom: 0.6rem;
        border: 1px solid rgba(38,166,154,0.25);
    }}
    .kpi-card {{
        background: linear-gradient(160deg, #0d2847 0%, #091b35 100%);
        padding: 1.5rem; border-radius: 16px; border: 1px solid rgba(38,166,154,0.12);
        text-align: center; transition: border-color 0.3s;
    }}
    .kpi-card:hover {{ border-color: rgba(38,166,154,0.35); }}
    .kpi-card .kpi-icon {{ font-size: 1.4rem; margin-bottom: 0.3rem; }}
    .kpi-card .kpi-value {{
        font-family: 'JetBrains Mono', monospace; font-size: 2rem; font-weight: 700;
        color: {TEAL}; margin: 0; line-height: 1.1;
    }}
    .kpi-card .kpi-label {{
        font-size: 0.72rem; color: {TEAL_LIGHT}; text-transform: uppercase;
        letter-spacing: 1.2px; margin-top: 0.4rem; font-weight: 500;
    }}
    .kpi-card .kpi-delta {{ font-family: 'JetBrains Mono', monospace; font-size: 0.82rem; margin-top: 0.25rem; font-weight: 600; }}
    .kpi-positive {{ color: {GREEN_SOFT}; }}
    .kpi-negative {{ color: {RED_SOFT}; }}
    .kpi-neutral {{ color: {TEAL_LIGHT}; }}
    .section-header {{
        display: flex; align-items: center; gap: 0.6rem;
        margin: 2rem 0 1rem 0; padding-bottom: 0.6rem;
        border-bottom: 1px solid rgba(38,166,154,0.15);
    }}
    .section-header h3 {{ color: {TEAL_ICE}; font-size: 1.15rem; font-weight: 700; margin: 0; }}
    .section-header .section-line {{ flex: 1; height: 1px; background: linear-gradient(90deg, rgba(38,166,154,0.3), transparent); }}
    section[data-testid="stSidebar"] {{ background: linear-gradient(180deg, {DEEP_NAVY}, {NAVY}); }}
    .sidebar-brand {{ text-align: center; padding: 1rem 0 0.5rem 0; }}
    .sidebar-brand .logo {{ font-size: 2.5rem; }}
    .sidebar-brand h2 {{ color: {TEAL_ICE}; font-size: 1.1rem; font-weight: 700; margin: 0.3rem 0 0 0; }}
    .sidebar-brand p {{ color: {TEAL_LIGHT}; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 2px; margin: 0; }}
    .sidebar-stats {{
        background: rgba(38,166,154,0.06); border: 1px solid rgba(38,166,154,0.1);
        border-radius: 10px; padding: 0.8rem 1rem; margin-top: 1rem;
    }}
    .sidebar-stats p {{ color: {TEAL_LIGHT}; font-size: 0.78rem; margin: 0.2rem 0; }}
    .sidebar-stats strong {{ color: {TEAL}; font-family: 'JetBrains Mono', monospace; }}
</style>
""", unsafe_allow_html=True)


# CACHE DE RECURSOS
@st.cache_resource
def cargar_modelo():
    return (
        joblib.load(MODEL_PATH),
        pd.read_csv(FEATURES_PATH, header=None)[0].tolist(),
    )


@st.cache_resource
def cargar_clima(mes):
    return cargar_clima_mes(mes)


@st.cache_resource
def cargar_mascara():
    if os.path.exists(SEA_MASK_PATH):
        with open(SEA_MASK_PATH, "rb") as f:
            return pickle.load(f)
    return None


@st.cache_data
def cargar_trip_stats():
    return pd.read_parquet(TRIP_STATS_PATH)


@st.cache_data
def cargar_validacion():
    for ext in [".parquet", ".csv"]:
        p = os.path.join(ROUTING_DIR, f"validation_results{ext}")
        if os.path.exists(p):
            return pd.read_parquet(p) if ext == ".parquet" else pd.read_csv(p)
    return None


@st.cache_data
def cargar_sensibilidad():
    datos = {}
    for nombre, archivo in [
        ("seasonal", "sensitivity_seasonal"),
        ("pareto", "sensitivity_pareto"),
        ("norfolk", "sensitivity_norfolk_jax"),
    ]:
        for ext in [".parquet", ".csv"]:
            p = os.path.join(ROUTING_DIR, f"{archivo}{ext}")
            if os.path.exists(p):
                datos[nombre] = (
                    pd.read_parquet(p) if ext == ".parquet" else pd.read_csv(p)
                )
                break
    return datos


def base_layout(height=380, mt=35):
    return dict(
        template="plotly_dark",
        paper_bgcolor="rgba(6,17,31,0.6)",
        plot_bgcolor="rgba(11,26,48,0.4)",
        height=height,
        font=dict(family="Inter", color=TEAL_LIGHT, size=12),
        margin=dict(l=50, r=30, t=mt, b=50),
    )

# CARGAR MÁSCARA AL INICIO
sea_mask = cargar_mascara()

# SIDEBAR
with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand"><div class="logo">⚓</div>
        <h2>AI Weather Routing</h2><p>Navegación Verde</p></div>
    """, unsafe_allow_html=True)
    st.markdown("---")
    page = st.radio(
        "Panel",
        ["🗺️ Optimización de Ruta", "✅ Validación Real", "📈 Sensibilidad",
         "📊 Análisis de Flota", "🌊 Clima Oceánico", "🔬 Modelo ML"],
        index=0,
    )
    st.markdown("---")

    mask_status = "✅ Activo" if sea_mask else "⚠️ No encontrado"
    mask_count = f"{sum(1 for v in sea_mask.values() if v):,}" if sea_mask else "N/A"

    st.markdown(f"""
    <div class="sidebar-stats">
        <p>📦 <strong>11,936</strong> buques analizados</p>
        <p>🚢 <strong>49,013</strong> viajes segmentados</p>
        <p>📡 <strong>90.1M</strong> pings AIS</p>
        <p>🌊 <strong>11.5 GB</strong> datos climáticos</p>
        <p>🎯 <strong>R² 0.678</strong> precisión del modelo</p>
        <p>✅ <strong>24</strong> viajes validados</p>
        <p>⛽ <strong>~30%</strong> ahorro conservador</p>
        <p>🗺️ Filtro tierra: <strong>{mask_status}</strong></p>
    </div>
    """, unsafe_allow_html=True)


# PÁGINA 1: OPTIMIZACIÓN DE RUTA
if page == "🗺️ Optimización de Ruta":
    st.markdown("""
    <div class="hero"><div class="badge">Motor de Optimización</div>
        <h1>🗺️ Planificador de Ruta Inteligente</h1>
        <p class="subtitle">Configure origen, destino y buque — el algoritmo A* encontrará la ruta de menor costo considerando condiciones climáticas reales</p>
    </div>""", unsafe_allow_html=True)

    # Puertos desde config/ + personalizado
    puertos = {**PUERTOS_DISPLAY, "Personalizado": None}

    c1, c2, c3 = st.columns([1, 1, 1])
    with c1:
        st.markdown("##### 📍 Origen")
        origen_sel = st.selectbox("Puerto de origen", list(puertos.keys()), index=0, label_visibility="collapsed")
        if origen_sel == "Personalizado":
            origen = (st.number_input("Lat orig", value=29.0, key="olat"),
                      st.number_input("Lon orig", value=-95.0, key="olon"))
        else:
            origen = puertos[origen_sel]
    with c2:
        st.markdown("##### 📍 Destino")
        destino_sel = st.selectbox("Puerto de destino", list(puertos.keys()), index=1, label_visibility="collapsed")
        if destino_sel == "Personalizado":
            destino = (st.number_input("Lat dest", value=26.0, key="dlat"),
                       st.number_input("Lon dest", value=-80.0, key="dlon"))
        else:
            destino = puertos[destino_sel]
    with c3:
        st.markdown("##### 🚢 Buque")
        tipo_buque = st.selectbox("Tipo", ["Carguero", "Tanquero"], label_visibility="collapsed")
        eslora = st.slider("Eslora (m)", 50, 400, 200)
        manga = st.slider("Manga (m)", 10, 65, 32)
        calado = st.slider("Calado (m)", 3, 22, 10)

    c4, c5 = st.columns(2)
    with c4:
        mes = st.selectbox(
            "Mes", list(range(1, 13)),
            format_func=lambda x: ["Ene", "Feb", "Mar", "Abr", "May", "Jun",
                                   "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"][x-1],
            index=5,
        )
        dia = st.slider("Día", 1, 28, 15)
    with c5:
        w_fuel = st.slider("Prioridad: Combustible ↔ Tiempo", 0.0, 1.0, 0.7, 0.05)
        w_time = 1 - w_fuel
        cf, ct2 = st.columns(2)
        cf.metric("Peso Fuel", f"{w_fuel:.0%}")
        ct2.metric("Peso Tiempo", f"{w_time:.0%}")

    buque = {
        "Length": float(eslora), "Width": float(manga), "Draft": float(calado),
        "is_tanker": 1 if tipo_buque == "Tanquero" else 0,
    }
    timestamp = f"2024-{mes:02d}-{dia:02d}T00:00:00"

    if sea_mask:
        st.info(f"🗺️ Filtro de tierra activo — {sum(1 for v in sea_mask.values() if v):,} nodos navegables en la máscara")
    else:
        st.warning("⚠️ Máscara de tierra no encontrada. La optimización funcionará sin filtro.")

    if st.button("🚀  Calcular Ruta Óptima", type="primary", width="stretch"):
        with st.spinner("⏳ Cargando modelo y datos climáticos..."):
            model, fl = cargar_modelo()
            dw, dwi, dc = cargar_clima(mes)
        prog = st.progress(0, text="Optimizando ruta con filtro de tierra..." if sea_mask else "Optimizando ruta...")

        # Llamada a la función unificada de src/optimizer.py
        resultado = optimizar_ruta(
            model=model,
            features_list=fl,
            origen=origen,
            destino=destino,
            buque=buque,
            timestamp=timestamp,
            ds_waves=dw,
            ds_wind=dwi,
            ds_currents=dc,
            sea_mask=sea_mask,
            resolucion=1.0,
            w_fuel=w_fuel,
            w_time=w_time,
        )
        prog.progress(100, text="Ruta encontrada ✅")
        st.session_state["resultado"] = resultado
        st.session_state["origen"] = origen
        st.session_state["destino"] = destino
        st.session_state["origen_sel"] = origen_sel
        st.session_state["destino_sel"] = destino_sel
        st.session_state["buque_result"] = buque

    if "resultado" in st.session_state:
        r = st.session_state["resultado"]
        og = st.session_state["origen"]
        ds = st.session_state["destino"]
        bq = st.session_state["buque_result"]

        if r:
            # Comparación con ruta ortodrómica
            do = haversine_nm(og[0], og[1], ds[0], ds[1])
            disp = estimar_desplazamiento(bq["Length"], bq["Width"], bq["Draft"], bq["is_tanker"])
            to = do / SOG_REFERENCIA
            fo = estimar_consumo_horario(SOG_REFERENCIA, disp) * to
            co2o = estimar_co2(fo)
            af = (1 - r["total_fuel_ton"] / fo) * 100
            ac = (1 - r["total_co2_ton"] / co2o) * 100

            st.markdown("""<div class="section-header"><h3>📈 Resultados</h3><div class="section-line"></div></div>""", unsafe_allow_html=True)

            k1, k2, k3, k4, k5 = st.columns(5)
            with k1:
                st.markdown(f"""<div class="kpi-card"><div class="kpi-icon">⛽</div>
                    <p class="kpi-value">{r['total_fuel_ton']:.1f}</p><p class="kpi-label">Combustible (ton)</p>
                    <p class="kpi-delta kpi-positive">▼ {abs(af):.1f}%</p></div>""", unsafe_allow_html=True)
            with k2:
                st.markdown(f"""<div class="kpi-card"><div class="kpi-icon">🌿</div>
                    <p class="kpi-value">{r['total_co2_ton']:.1f}</p><p class="kpi-label">CO₂ (ton)</p>
                    <p class="kpi-delta kpi-positive">▼ {abs(ac):.1f}%</p></div>""", unsafe_allow_html=True)
            with k3:
                st.markdown(f"""<div class="kpi-card"><div class="kpi-icon">⏱️</div>
                    <p class="kpi-value">{r['total_time_hours']:.0f}h</p><p class="kpi-label">Tiempo</p>
                    <p class="kpi-delta kpi-neutral">{r['total_time_hours']/24:.1f} días</p></div>""", unsafe_allow_html=True)
            with k4:
                st.markdown(f"""<div class="kpi-card"><div class="kpi-icon">🏎️</div>
                    <p class="kpi-value">{r['avg_sog']:.1f}</p><p class="kpi-label">SOG prom. (kn)</p>
                    <p class="kpi-delta kpi-neutral">{r['total_distance_nm']:.0f} nm</p></div>""", unsafe_allow_html=True)
            with k5:
                ahorro_usd = (fo - r["total_fuel_ton"]) * HFO_PRICE_USD_PER_TON
                st.markdown(f"""<div class="kpi-card"><div class="kpi-icon">💰</div>
                    <p class="kpi-value">${ahorro_usd:,.0f}</p><p class="kpi-label">Ahorro estimado</p>
                    <p class="kpi-delta kpi-positive">@${HFO_PRICE_USD_PER_TON:.0f}/ton HFO</p></div>""", unsafe_allow_html=True)

            if "nodos_filtrados" in r and r["nodos_filtrados"] > 0:
                st.caption(f"🗺️ Grafo: {r['nodos_navegables']} nodos navegables | {r['nodos_filtrados']} nodos de tierra filtrados | {r['nodos_explorados']} explorados por A*")

            # Mapa
            st.markdown("""<div class="section-header"><h3>🗺️ Mapa de Navegación</h3><div class="section-line"></div></div>""", unsafe_allow_html=True)

            clat = (og[0] + ds[0]) / 2
            clon = (og[1] + ds[1]) / 2
            mapa = folium.Map(location=[clat, clon], zoom_start=5, tiles="CartoDB dark_matter")
            folium.PolyLine([[og[0], og[1]], [ds[0], ds[1]]],
                            color=RED_SOFT, weight=2, opacity=0.6, dash_array="8",
                            tooltip="Ruta ortodrómica").add_to(mapa)
            folium.PolyLine([[p[0], p[1]] for p in r["path"]],
                            color=TEAL, weight=4, opacity=0.95,
                            tooltip="Ruta optimizada (ML+A*)").add_to(mapa)
            for i, p in enumerate(r["path"]):
                if i == 0:
                    folium.Marker([p[0], p[1]],
                                  popup=f"<b>Origen</b><br>{st.session_state['origen_sel']}",
                                  icon=folium.Icon(color="green", icon="anchor", prefix="fa")).add_to(mapa)
                elif i == len(r["path"]) - 1:
                    folium.Marker([p[0], p[1]],
                                  popup=f"<b>Destino</b><br>{st.session_state['destino_sel']}",
                                  icon=folium.Icon(color="red", icon="flag-checkered", prefix="fa")).add_to(mapa)
                else:
                    folium.CircleMarker([p[0], p[1]], radius=6, color=TEAL,
                                        fill=True, fill_opacity=0.9, weight=2,
                                        popup=f"<b>WP {i}</b><br>({p[0]:.1f}°, {p[1]:.1f}°)").add_to(mapa)
            legend = f"""<div style="position:fixed;bottom:40px;left:50px;background:rgba(6,17,31,0.92);padding:12px 18px;border-radius:10px;border:1px solid rgba(38,166,154,0.3);font-family:Inter;font-size:12px;color:{TEAL_ICE};z-index:9999;">
                <b>Leyenda</b><br><span style="color:{TEAL};">━━━</span> Ruta optimizada (ML+A*)<br><span style="color:{RED_SOFT};">╌╌╌</span> Ruta ortodrómica</div>"""
            mapa.get_root().html.add_child(folium.Element(legend))
            st_folium(mapa, width=None, height=480)

            # Gráficos de segmentos
            if not r["details"].empty:
                st.markdown("""<div class="section-header"><h3>📊 Perfil de Navegación</h3><div class="section-line"></div></div>""", unsafe_allow_html=True)
                df_d = r["details"].copy()
                df_d["seg"] = range(1, len(df_d) + 1)
                gc1, gc2 = st.columns(2)
                with gc1:
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=df_d["seg"], y=df_d["sog"], name="SOG (kn)",
                                             line=dict(color=TEAL, width=3), mode="lines+markers",
                                             marker=dict(size=8), fill="tozeroy", fillcolor="rgba(38,166,154,0.1)"))
                    fig.add_trace(go.Scatter(x=df_d["seg"], y=df_d["consumo_ton"] * 1000, name="Consumo (kg)",
                                             line=dict(color=AMBER, width=2, dash="dot"), mode="lines+markers",
                                             marker=dict(size=6), yaxis="y2"))
                    fig.update_layout(**base_layout(370, mt=60),
                                      title=dict(text="Velocidad y Consumo", font=dict(size=14, color=TEAL_ICE), y=0.98),
                                      yaxis=dict(title="SOG (nudos)", title_font_color=TEAL),
                                      yaxis2=dict(title="Consumo (kg)", title_font_color=AMBER, overlaying="y", side="right"),
                                      xaxis=dict(title="Segmento"),
                                      legend=dict(orientation="h", yanchor="bottom", y=1.08, font=dict(size=10)))
                    st.plotly_chart(fig, width="stretch")
                with gc2:
                    fig2 = go.Figure()
                    fig2.add_trace(go.Bar(x=df_d["seg"], y=df_d["VHM0"], name="Olas (m)", marker_color=TEAL, opacity=0.7))
                    fig2.add_trace(go.Bar(x=df_d["seg"], y=df_d["wind_speed"], name="Viento (m/s)", marker_color=AMBER, opacity=0.7))
                    if "current_speed" in df_d.columns:
                        fig2.add_trace(go.Bar(x=df_d["seg"], y=df_d["current_speed"], name="Corriente (m/s)",
                                              marker_color="#7e57c2", opacity=0.7))
                    fig2.update_layout(**base_layout(370, mt=60), barmode="group",
                                       title=dict(text="Condiciones Climáticas", font=dict(size=14, color=TEAL_ICE), y=0.98),
                                       xaxis=dict(title="Segmento"), yaxis=dict(title="Magnitud"),
                                       legend=dict(orientation="h", yanchor="bottom", y=1.08, font=dict(size=10)))
                    st.plotly_chart(fig2, width="stretch")

            # Tabla comparativa
            st.markdown("""<div class="section-header"><h3>⚖️ Comparación: Optimizada vs Ortodrómica</h3><div class="section-line"></div></div>""", unsafe_allow_html=True)
            comp = pd.DataFrame({
                "Métrica": ["Distancia (nm)", "Tiempo (horas)", "Combustible (ton)", "CO₂ (ton)", "Costo fuel (USD)", "Velocidad prom. (kn)"],
                "Ortodrómica": [f"{do:.0f}", f"{to:.1f}", f"{fo:.1f}", f"{co2o:.1f}", f"${fo*HFO_PRICE_USD_PER_TON:,.0f}", f"{SOG_REFERENCIA:.1f}"],
                "Optimizada": [f"{r['total_distance_nm']:.0f}", f"{r['total_time_hours']:.1f}", f"{r['total_fuel_ton']:.1f}",
                               f"{r['total_co2_ton']:.1f}", f"${r['total_fuel_ton']*HFO_PRICE_USD_PER_TON:,.0f}", f"{r['avg_sog']:.1f}"],
                "Δ Ahorro": [f"{(1-r['total_distance_nm']/do)*100:+.1f}%", f"{(1-r['total_time_hours']/to)*100:+.1f}%",
                             f"{af:+.1f}%", f"{ac:+.1f}%", f"${ahorro_usd:+,.0f}", ""],
            })
            st.dataframe(comp, width="stretch", hide_index=True)
        else:
            st.error("❌ No se encontró una ruta viable. Intente con puertos más cercanos.")


# PÁGINA 2: VALIDACIÓN CONTRA RUTAS REALES

elif page == "✅ Validación Real":
    st.markdown("""
    <div class="hero"><div class="badge">Backtesting</div>
        <h1>✅ Validación contra Rutas Reales</h1>
        <p class="subtitle">Comparación de rutas optimizadas vs viajes históricos AIS — 24 viajes, 8 pares de puertos</p>
    </div>""", unsafe_allow_html=True)

    df_val = cargar_validacion()

    if df_val is not None and len(df_val) > 0:
        df_val["ratio_dist"] = df_val["real_dist_nm"] / df_val["opt_dist_nm"]
        UMBRAL_COMPARABLE = 1.35
        df_val["tipo_ruta"] = df_val["ratio_dist"].apply(
            lambda x: "Ruta comparable" if x <= UMBRAL_COMPARABLE else "Ruta con desvío"
        )

        n_comp = (df_val["tipo_ruta"] == "Ruta comparable").sum()
        n_desv = (df_val["tipo_ruta"] == "Ruta con desvío").sum()
        ahorro_comp = df_val[df_val["tipo_ruta"] == "Ruta comparable"]["ahorro_fuel_vs_real_pct"].median()
        ahorro_desv = df_val[df_val["tipo_ruta"] == "Ruta con desvío"]["ahorro_fuel_vs_real_pct"].median()
        ahorro_global = df_val["ahorro_fuel_vs_real_pct"].median()
        ahorro_usd_total = df_val["ahorro_fuel_usd"].sum()

        k1, k2, k3, k4, k5 = st.columns(5)
        with k1:
            st.markdown(f"""<div class="kpi-card"><div class="kpi-icon">🚢</div>
                <p class="kpi-value">{len(df_val)}</p><p class="kpi-label">Viajes analizados</p></div>""", unsafe_allow_html=True)
        with k2:
            st.markdown(f"""<div class="kpi-card"><div class="kpi-icon">⛽</div>
                <p class="kpi-value">{ahorro_global:.0f}%</p><p class="kpi-label">Ahorro mediana</p>
                <p class="kpi-delta kpi-positive">vs rutas reales</p></div>""", unsafe_allow_html=True)
        with k3:
            st.markdown(f"""<div class="kpi-card"><div class="kpi-icon">🎯</div>
                <p class="kpi-value">{ahorro_comp:.0f}%</p><p class="kpi-label">Rutas comparables</p>
                <p class="kpi-delta kpi-neutral">{n_comp} viajes</p></div>""", unsafe_allow_html=True)
        with k4:
            st.markdown(f"""<div class="kpi-card"><div class="kpi-icon">↗️</div>
                <p class="kpi-value">{ahorro_desv:.0f}%</p><p class="kpi-label">Rutas con desvío</p>
                <p class="kpi-delta kpi-neutral">{n_desv} viajes</p></div>""", unsafe_allow_html=True)
        with k5:
            st.markdown(f"""<div class="kpi-card"><div class="kpi-icon">💰</div>
                <p class="kpi-value">${ahorro_usd_total/1000:,.0f}K</p><p class="kpi-label">Ahorro total USD</p>
                <p class="kpi-delta kpi-positive">@${HFO_PRICE_USD_PER_TON:.0f}/ton HFO</p></div>""", unsafe_allow_html=True)

        st.markdown(f"""
        <div style="background:rgba(38,166,154,0.08); border:1px solid rgba(38,166,154,0.2); border-radius:10px; padding:1rem 1.2rem; margin:1rem 0; font-size:0.82rem; color:{TEAL_LIGHT};">
            <b style="color:{TEAL_ICE};">📋 Metodología de segmentación:</b> Los viajes se clasifican como <b>comparables</b> cuando la distancia real es ≤35% mayor que la optimizada.
            Los viajes <b>con desvío</b> recorrieron distancias significativamente mayores (escalas, cabotaje), por lo que parte del ahorro no es atribuible solo a la optimización climática.
            <b>La métrica conservadora de ahorro es {ahorro_comp:.0f}%</b> (mediana de rutas comparables).
        </div>
        """, unsafe_allow_html=True)

        # Gráfico por par de puertos
        st.markdown("""<div class="section-header"><h3>⛽ Ahorro por Par de Puertos</h3><div class="section-line"></div></div>""", unsafe_allow_html=True)
        resumen = df_val.groupby(["origen", "destino", "tipo_ruta"]).agg(
            n=("trip_id", "count"),
            ahorro_median=("ahorro_fuel_vs_real_pct", "median"),
            ahorro_usd=("ahorro_fuel_usd", "mean"),
        ).reset_index()
        resumen["ruta"] = resumen["origen"] + " → " + resumen["destino"]
        resumen = resumen.sort_values("ahorro_median", ascending=True)

        fig = go.Figure()
        for tipo, color in [("Ruta comparable", TEAL), ("Ruta con desvío", AMBER)]:
            sub = resumen[resumen["tipo_ruta"] == tipo]
            fig.add_trace(go.Bar(
                y=sub["ruta"], x=sub["ahorro_median"], orientation="h", name=tipo,
                marker_color=color, opacity=0.85,
                text=sub.apply(lambda r: f"{r['ahorro_median']:.0f}% ({r['n']}v)", axis=1),
                textposition="outside", textfont=dict(size=11),
            ))
        fig.update_layout(**base_layout(420, mt=65), barmode="group",
                          title=dict(text="Ahorro de combustible vs ruta real (mediana)", font=dict(size=14, color=TEAL_ICE), y=0.98),
                          xaxis=dict(title="Ahorro (%)", range=[0, 85]),
                          yaxis=dict(title=""),
                          legend=dict(orientation="h", yanchor="bottom", y=1.08, font=dict(size=10)))
        st.plotly_chart(fig, width="stretch")

        # Tabla detallada
        st.markdown("""<div class="section-header"><h3>📋 Detalle por Viaje</h3><div class="section-line"></div></div>""", unsafe_allow_html=True)
        df_show = df_val[["origen", "destino", "tipo_ruta", "mes", "real_dist_nm", "opt_dist_nm",
                          "real_fuel_ton", "opt_fuel_ton", "ahorro_fuel_vs_real_pct", "ahorro_fuel_usd"]].copy()
        df_show.columns = ["Origen", "Destino", "Tipo", "Mes", "Dist Real (nm)", "Dist Opt (nm)",
                           "Fuel Real (ton)", "Fuel Opt (ton)", "Ahorro (%)", "Ahorro (USD)"]
        df_show["Ahorro (%)"] = df_show["Ahorro (%)"].round(1)
        df_show["Ahorro (USD)"] = df_show["Ahorro (USD)"].apply(lambda x: f"${x:,.0f}")
        df_show["Dist Real (nm)"] = df_show["Dist Real (nm)"].round(0).astype(int)
        df_show["Dist Opt (nm)"] = df_show["Dist Opt (nm)"].round(0).astype(int)
        df_show["Fuel Real (ton)"] = df_show["Fuel Real (ton)"].round(1)
        df_show["Fuel Opt (ton)"] = df_show["Fuel Opt (ton)"].round(1)
        st.dataframe(df_show.sort_values("Ahorro (%)", ascending=False), width="stretch", hide_index=True)
    else:
        st.warning("⚠️ No se encontraron resultados de validación. Ejecute `validation/validation_vs_real.py` primero.")
        st.info(f"El archivo esperado es `{ROUTING_DIR}/validation_results.parquet` o `.csv`")


# PÁGINA 3: SENSIBILIDAD
elif page == "📈 Sensibilidad":
    st.markdown("""
    <div class="hero"><div class="badge">Análisis Estacional & Trade-offs</div>
        <h1>📈 Sensibilidad</h1>
        <p class="subtitle">Variación estacional y frontera de Pareto fuel/tiempo</p>
    </div>""", unsafe_allow_html=True)

    sens = cargar_sensibilidad()

    if sens.get("seasonal") is not None and len(sens["seasonal"]) > 0:
        df_s = sens["seasonal"]
        mejor = df_s.loc[df_s["fuel_ton"].idxmin()]
        peor = df_s.loc[df_s["fuel_ton"].idxmax()]
        variacion = (peor["fuel_ton"] / mejor["fuel_ton"] - 1) * 100

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            st.markdown(f"""<div class="kpi-card"><div class="kpi-icon">🏆</div>
                <p class="kpi-value">{mejor['mes_nombre']}</p><p class="kpi-label">Mejor mes</p>
                <p class="kpi-delta kpi-positive">{mejor['fuel_ton']:.0f} ton</p></div>""", unsafe_allow_html=True)
        with k2:
            st.markdown(f"""<div class="kpi-card"><div class="kpi-icon">⚠️</div>
                <p class="kpi-value">{peor['mes_nombre']}</p><p class="kpi-label">Peor mes</p>
                <p class="kpi-delta kpi-negative">{peor['fuel_ton']:.0f} ton</p></div>""", unsafe_allow_html=True)
        with k3:
            st.markdown(f"""<div class="kpi-card"><div class="kpi-icon">📊</div>
                <p class="kpi-value">{variacion:.0f}%</p><p class="kpi-label">Variación anual</p>
                <p class="kpi-delta kpi-neutral">fuel entre meses</p></div>""", unsafe_allow_html=True)
        with k4:
            ahorro_usd_anual = (peor["fuel_ton"] - mejor["fuel_ton"]) * HFO_PRICE_USD_PER_TON
            st.markdown(f"""<div class="kpi-card"><div class="kpi-icon">💰</div>
                <p class="kpi-value">${ahorro_usd_anual:,.0f}</p><p class="kpi-label">Δ USD/viaje</p>
                <p class="kpi-delta kpi-neutral">mejor vs peor mes</p></div>""", unsafe_allow_html=True)

        # Estacionalidad
        st.markdown("""<div class="section-header"><h3>🗓️ Estacionalidad Houston → Miami</h3><div class="section-line"></div></div>""", unsafe_allow_html=True)
        gc1, gc2 = st.columns(2)
        with gc1:
            fig_est = go.Figure()
            fig_est.add_trace(go.Bar(x=df_s["mes_nombre"], y=df_s["fuel_ton"], name="Combustible (ton)",
                                     marker_color=[TEAL if r["fuel_ton"] <= df_s["fuel_ton"].median() else AMBER
                                                   for _, r in df_s.iterrows()],
                                     opacity=0.85, text=df_s["fuel_ton"].round(1),
                                     textposition="outside", textfont=dict(size=10)))
            fig_est.add_hline(y=df_s["fuel_ton"].mean(), line_dash="dash", line_color="rgba(255,255,255,0.3)",
                              annotation_text=f"Media: {df_s['fuel_ton'].mean():.1f} ton",
                              annotation_font_color=TEAL_LIGHT)
            fig_est.update_layout(**base_layout(370, mt=50), showlegend=False,
                                  title=dict(text="Consumo por mes", font=dict(size=13, color=TEAL_ICE)),
                                  xaxis=dict(title=""), yaxis=dict(title="Combustible (ton)"))
            st.plotly_chart(fig_est, width="stretch")
        with gc2:
            fig_cond = go.Figure()
            fig_cond.add_trace(go.Scatter(x=df_s["mes_nombre"], y=df_s["avg_wind"], name="Viento (m/s)",
                                          line=dict(color=AMBER, width=3), mode="lines+markers", marker=dict(size=8)))
            fig_cond.add_trace(go.Scatter(x=df_s["mes_nombre"], y=df_s["avg_sog"], name="SOG (kn)",
                                          line=dict(color=TEAL, width=3), mode="lines+markers",
                                          marker=dict(size=8), yaxis="y2"))
            fig_cond.update_layout(**base_layout(370, mt=55),
                                   title=dict(text="Condiciones y velocidad por mes", font=dict(size=13, color=TEAL_ICE)),
                                   yaxis=dict(title="Viento (m/s)", title_font_color=AMBER),
                                   yaxis2=dict(title="SOG (kn)", title_font_color=TEAL, overlaying="y", side="right"),
                                   legend=dict(orientation="h", yanchor="bottom", y=1.08, font=dict(size=10)))
            st.plotly_chart(fig_cond, width="stretch")

        # Pareto
        if sens.get("pareto") is not None and len(sens["pareto"]) > 0:
            df_p = sens["pareto"]
            st.markdown("""<div class="section-header"><h3>⚖️ Frontera de Pareto: Fuel vs Tiempo</h3><div class="section-line"></div></div>""", unsafe_allow_html=True)
            fig_pareto = go.Figure()
            fig_pareto.add_trace(go.Scatter(x=df_p["tiempo_h"], y=df_p["fuel_ton"], mode="lines+markers",
                                            line=dict(color=TEAL, width=3),
                                            marker=dict(size=10, color=TEAL, line=dict(width=2, color="white")),
                                            text=df_p["label"],
                                            hovertemplate="<b>%{text}</b><br>Tiempo: %{x:.0f}h<br>Fuel: %{y:.1f} ton<extra></extra>"))
            fig_pareto.update_layout(**base_layout(370, mt=55),
                                     title=dict(text="Trade-off: Combustible vs Tiempo", font=dict(size=13, color=TEAL_ICE)),
                                     xaxis=dict(title="Tiempo de viaje (horas)"),
                                     yaxis=dict(title="Combustible (ton)"))
            st.plotly_chart(fig_pareto, width="stretch")
    else:
        st.warning("⚠️ No se encontraron datos de sensibilidad. Ejecute `validation/sensitivity_analysis.py` primero.")


# PÁGINA 4: ANÁLISIS DE FLOTA
elif page == "📊 Análisis de Flota":
    st.markdown("""
    <div class="hero"><div class="badge">Inteligencia de Flota</div>
        <h1>📊 Análisis de Flota</h1>
        <p class="subtitle">49,013 viajes de buques cargo y tanqueros en Golfo de México + Costa Este — 2024</p>
    </div>""", unsafe_allow_html=True)
    try:
        ts = cargar_trip_stats()
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            st.markdown(f"""<div class="kpi-card"><div class="kpi-icon">🚢</div><p class="kpi-value">{len(ts):,}</p><p class="kpi-label">Viajes</p></div>""", unsafe_allow_html=True)
        with k2:
            st.markdown(f"""<div class="kpi-card"><div class="kpi-icon">🔑</div><p class="kpi-value">{ts['mmsi'].nunique():,}</p><p class="kpi-label">Buques únicos</p></div>""", unsafe_allow_html=True)
        with k3:
            st.markdown(f"""<div class="kpi-card"><div class="kpi-icon">⏱️</div><p class="kpi-value">{ts['duracion_horas'].mean():.0f}h</p><p class="kpi-label">Duración media</p></div>""", unsafe_allow_html=True)
        with k4:
            st.markdown(f"""<div class="kpi-card"><div class="kpi-icon">🏎️</div><p class="kpi-value">{ts['sog_mean'].mean():.1f} kn</p><p class="kpi-label">SOG medio</p></div>""", unsafe_allow_html=True)

        gc1, gc2 = st.columns(2)
        with gc1:
            st.markdown("""<div class="section-header"><h3>Distribución de Duración</h3><div class="section-line"></div></div>""", unsafe_allow_html=True)
            fig = px.histogram(ts, x="duracion_horas", nbins=60, color_discrete_sequence=[TEAL],
                               labels={"duracion_horas": "Duración (horas)"})
            fig.update_layout(**base_layout(320), showlegend=False)
            st.plotly_chart(fig, width="stretch")
        with gc2:
            st.markdown("""<div class="section-header"><h3>Distribución de Velocidad</h3><div class="section-line"></div></div>""", unsafe_allow_html=True)
            fig = px.histogram(ts, x="sog_mean", nbins=60, color_discrete_sequence=[AMBER],
                               labels={"sog_mean": "SOG medio (nudos)"})
            fig.update_layout(**base_layout(320), showlegend=False)
            st.plotly_chart(fig, width="stretch")

        st.markdown("""<div class="section-header"><h3>🗺️ Orígenes de Viajes</h3><div class="section-line"></div></div>""", unsafe_allow_html=True)
        samp = ts.sample(min(5000, len(ts)), random_state=42)
        fig_map = px.scatter_mapbox(samp, lat="lat_inicio", lon="lon_inicio", color="sog_mean",
                                    size="duracion_horas", size_max=8, color_continuous_scale="Tealgrn",
                                    zoom=3, center=dict(lat=30, lon=-85), mapbox_style="carto-darkmatter",
                                    labels={"sog_mean": "SOG", "duracion_horas": "Duración(h)"},
                                    opacity=0.6, height=500)
        fig_map.update_layout(margin=dict(l=0, r=0, t=0, b=0))
        st.plotly_chart(fig_map, width="stretch")
    except Exception as e:
        st.error(f"Error cargando datos: {e}")


# PÁGINA 5: CLIMA OCEÁNICO
elif page == "🌊 Clima Oceánico":
    st.markdown("""
    <div class="hero"><div class="badge">Copernicus Marine Service</div>
        <h1>🌊 Visualización Climática</h1>
        <p class="subtitle">Mapas de calor de condiciones oceánicas — datos reales 2024</p>
    </div>""", unsafe_allow_html=True)

    cc1, cc2 = st.columns(2)
    with cc1:
        mes_clima = st.selectbox(
            "Mes", list(range(1, 13)),
            format_func=lambda x: ["Ene", "Feb", "Mar", "Abr", "May", "Jun",
                                   "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"][x-1],
            index=0,
        )
    with cc2:
        var_clima = st.selectbox("Variable",
                                 ["Altura de Olas (VHM0)", "Velocidad del Viento", "Velocidad de Corrientes"])

    if st.button("🌊 Generar Mapa de Calor", type="primary", width="stretch"):
        with st.spinner("Cargando datos climáticos..."):
            dw, dwi, dc = cargar_clima(mes_clima)
        st.session_state["clima_data"] = {"dw": dw, "dwi": dwi, "dc": dc, "var": var_clima, "mes": mes_clima}

    if "clima_data" in st.session_state:
        cd = st.session_state["clima_data"]
        dw = cd["dw"]; dwi = cd["dwi"]; dc = cd["dc"]; vc = cd["var"]; mc = cd["mes"]

        with st.spinner("Procesando mapa de calor..."):
            if "Olas" in vc:
                data = dw["VHM0"].isel(time=0).values
                lats = dw["latitude"].values
                lons = dw["longitude"].values
                unit = "m"; cmap = "YlOrRd"; vmax = 4
            elif "Viento" in vc:
                data = np.sqrt(dwi["eastward_wind"].isel(time=0).values**2 +
                               dwi["northward_wind"].isel(time=0).values**2)
                lats = dwi["latitude"].values
                lons = dwi["longitude"].values
                unit = "m/s"; cmap = "Viridis"; vmax = 15
            else:
                data = np.sqrt(dc["uo"].isel(time=0).values**2 + dc["vo"].isel(time=0).values**2)
                lats = dc["latitude"].values
                lons = dc["longitude"].values
                unit = "m/s"; cmap = "Plasma"; vmax = 1.5

            step = max(1, len(lats) // 80)
            fig = go.Figure(data=go.Heatmap(z=data[::step, ::step], x=lons[::step], y=lats[::step],
                                            colorscale=cmap, zmin=0, zmax=vmax,
                                            colorbar=dict(title=dict(text=unit, font=dict(color=TEAL_ICE)),
                                                          tickfont=dict(color=TEAL_LIGHT)),
                                            hoverongaps=False))
            mn = ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"][mc-1]
            fig.update_layout(**base_layout(500),
                              title=dict(text=f"{vc} — {mn} 2024", font=dict(size=15, color=TEAL_ICE)),
                              xaxis=dict(title="Longitud", scaleanchor="y"),
                              yaxis=dict(title="Latitud"))
            st.plotly_chart(fig, width="stretch")

            valid = data[~np.isnan(data)]
            st.markdown("""<div class="section-header"><h3>📈 Estadísticas</h3><div class="section-line"></div></div>""", unsafe_allow_html=True)
            s1, s2, s3, s4 = st.columns(4)
            with s1:
                st.markdown(f"""<div class="kpi-card"><p class="kpi-value">{np.mean(valid):.2f}</p><p class="kpi-label">Media ({unit})</p></div>""", unsafe_allow_html=True)
            with s2:
                st.markdown(f"""<div class="kpi-card"><p class="kpi-value">{np.median(valid):.2f}</p><p class="kpi-label">Mediana ({unit})</p></div>""", unsafe_allow_html=True)
            with s3:
                st.markdown(f"""<div class="kpi-card"><p class="kpi-value">{np.max(valid):.2f}</p><p class="kpi-label">Máximo ({unit})</p></div>""", unsafe_allow_html=True)
            with s4:
                st.markdown(f"""<div class="kpi-card"><p class="kpi-value">{np.std(valid):.2f}</p><p class="kpi-label">Desv. Std ({unit})</p></div>""", unsafe_allow_html=True)

# PÁGINA 6: MODELO ML
elif page == "🔬 Modelo ML":
    st.markdown("""
    <div class="hero"><div class="badge">Digital Twin</div>
        <h1>🔬 Simulador de Velocidad</h1>
        <p class="subtitle">XGBoost entrenado con 8M de pings AIS enriquecidos — predice SOG dado clima y buque</p>
    </div>""", unsafe_allow_html=True)

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        st.markdown("""<div class="kpi-card"><p class="kpi-value">0.678</p><p class="kpi-label">R² Score</p></div>""", unsafe_allow_html=True)
    with k2:
        st.markdown("""<div class="kpi-card"><p class="kpi-value">2.01</p><p class="kpi-label">RMSE (kn)</p></div>""", unsafe_allow_html=True)
    with k3:
        st.markdown("""<div class="kpi-card"><p class="kpi-value">1.39</p><p class="kpi-label">MAE (kn)</p></div>""", unsafe_allow_html=True)
    with k4:
        st.markdown("""<div class="kpi-card"><p class="kpi-value">25</p><p class="kpi-label">Features</p></div>""", unsafe_allow_html=True)
    with k5:
        st.markdown("""<div class="kpi-card"><p class="kpi-value">69.1M</p><p class="kpi-label">Pings train</p></div>""", unsafe_allow_html=True)

    gc1, gc2 = st.columns(2)
    with gc1:
        st.markdown("""<div class="section-header"><h3>Importancia de Features</h3><div class="section-line"></div></div>""", unsafe_allow_html=True)
        fi = pd.DataFrame({
            "Feature": ["current_head_comp.", "is_tanker", "current_x_angle", "Length", "Width",
                        "L/W ratio", "displacement", "beaufort", "Draft", "beam/draft", "wind_speed", "wind²"],
            "Importance": [100, 93, 77, 57, 53, 53, 47, 43, 33, 33, 27, 27],
            "Categoría": ["Corriente", "Buque", "Corriente", "Buque", "Buque", "Buque",
                          "Buque", "Viento", "Buque", "Buque", "Viento", "Viento"],
        })
        fig = px.bar(fi, x="Importance", y="Feature", orientation="h", color="Categoría",
                     color_discrete_map={"Corriente": "#7e57c2", "Buque": TEAL, "Viento": AMBER})
        fig.update_layout(**base_layout(420), yaxis=dict(autorange="reversed"),
                          legend=dict(orientation="h", yanchor="bottom", y=1.02, font=dict(size=11)))
        st.plotly_chart(fig, width="stretch")
    with gc2:
        st.markdown("""<div class="section-header"><h3>Error por Rango de SOG</h3><div class="section-line"></div></div>""", unsafe_allow_html=True)
        ed = pd.DataFrame({
            "Rango SOG": ["2-5", "5-8", "8-10", "10-12", "12-15", "15-20", "20-30"],
            "MAE": [4.09, 2.53, 1.28, 0.78, 1.04, 1.78, 2.40],
            "RMSE": [4.94, 3.10, 1.68, 1.06, 1.33, 2.25, 3.09],
        })
        fig = go.Figure()
        fig.add_trace(go.Bar(x=ed["Rango SOG"], y=ed["MAE"], name="MAE", marker_color=TEAL,
                             text=ed["MAE"], textposition="outside", textfont=dict(size=10)))
        fig.add_trace(go.Bar(x=ed["Rango SOG"], y=ed["RMSE"], name="RMSE", marker_color=NAVY_MID,
                             marker_line_color=TEAL, marker_line_width=1.5))
        fig.update_layout(**base_layout(420), barmode="group",
                          xaxis_title="Rango SOG (nudos)", yaxis_title="Error (nudos)",
                          legend=dict(orientation="h", yanchor="bottom", y=1.02, font=dict(size=11)))
        st.plotly_chart(fig, width="stretch")