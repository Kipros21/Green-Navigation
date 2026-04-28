import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
import lightgbm as lgb
import time
import gc
import joblib

# CONFIGURACIÓN
DATA_DIR = "data"
MODEL_DIR = "models"
import os
os.makedirs(MODEL_DIR, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.2

# DEFINICIÓN DE FEATURES

# Features principales (siempre disponibles en logs_model)
FEATURES_BASE = [
    # Clima - Olas
    'VHM0',                 # Altura significante de olas (m)
    'VTM10',                # Periodo medio de olas (s)
    'wave_rel_angle',       # Ángulo relativo buque-olas (0-180°)
    
    # Clima - Viento
    'wind_speed',           # Velocidad del viento (m/s)
    'wind_rel_angle',       # Ángulo relativo buque-viento (0-180°)
    'wind_head_component',  # Viento proyectado en dirección del buque
    
    # Buque
    'Length',               # Eslora (m)
    'Width',                # Manga (m)
    'length_width_ratio',   # Ratio eslora/manga
    'is_tanker',            # Tipo (0=carguero, 1=tanquero)
]

# Features opcionales (pueden tener NaN adicionales)
FEATURES_CORRIENTES = [
    'current_speed',            # Velocidad de corriente (m/s)
    'current_rel_angle',        # Ángulo relativo buque-corriente
    'current_head_component',   # Corriente proyectada
]

FEATURES_DRAFT = [
    'Draft',                # Calado (m)
]

TARGET = 'SOG'

# CARGAR DATOS (muestreo estratificado para manejar volumen)
print(f"ENTRENAMIENTO MODELO BASELINE")
print(f"Target: {TARGET}")
print(f"Features base: {len(FEATURES_BASE)}")

# Cargar todos los meses y tomar una muestra
print(f"\nCargando datos...")
dfs = []
for mes in range(1, 13):
    df = pd.read_parquet(f'{DATA_DIR}/logs_model_{mes:02d}.parquet')
    dfs.append(df)
    print(f"  Mes {mes:02d}: {len(df):,} pings")

df_full = pd.concat(dfs, ignore_index=True)
del dfs
gc.collect()

total_pings = len(df_full)
print(f"\nTotal pings disponibles: {total_pings:,}")

# Muestreo: tomar máximo 5M de pings para entrenamiento eficiente
MAX_SAMPLE = 5_000_000
if total_pings > MAX_SAMPLE:
    df_sample = df_full.sample(n=MAX_SAMPLE, random_state=RANDOM_STATE)
    print(f"Muestra para entrenamiento: {MAX_SAMPLE:,} pings ({MAX_SAMPLE/total_pings*100:.1f}%)")
else:
    df_sample = df_full
    print(f"Usando todos los pings: {total_pings:,}")

del df_full
gc.collect()

# PREPARAR FEATURES
print(f"\nPreparando features...")

# Modelo 1: Solo features base (sin corrientes ni draft)
features_m1 = FEATURES_BASE.copy()

# Modelo 2: Base + Draft
features_m2 = FEATURES_BASE + FEATURES_DRAFT

# Modelo 3: Base + Draft + Corrientes (solo pings que tengan todo)
features_m3 = FEATURES_BASE + FEATURES_DRAFT + FEATURES_CORRIENTES

# FUNCIÓN DE ENTRENAMIENTO Y EVALUACIÓN
def entrenar_y_evaluar(df, features, nombre_modelo, usar_lgb=False):
    """
    Entrena un modelo y reporta métricas.
    """
    print(f"MODELO: {nombre_modelo}")
    
    # Filtrar NaN en las features seleccionadas
    df_clean = df.dropna(subset=features + [TARGET])
    print(f"  Pings con datos completos: {len(df_clean):,}")
    
    if len(df_clean) < 1000:
        print(f"  Muy pocos datos, saltando...")
        return None, None
    
    X = df_clean[features]
    y = df_clean[TARGET]
    
    # Split train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    
    print(f"  Train: {len(X_train):,} | Test: {len(X_test):,}")
    print(f"  Features: {len(features)}")
    
    resultados = {}
    
    # --- XGBoost ---
    print(f"\n  Entrenando XGBoost...")
    inicio = time.time()
    
    xgb_model = xgb.XGBRegressor(
        n_estimators=500,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=10,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        tree_method='hist',
        early_stopping_rounds=20,
    )
    
    xgb_model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False
    )
    
    y_pred_xgb = xgb_model.predict(X_test)
    elapsed_xgb = time.time() - inicio
    
    rmse_xgb = np.sqrt(mean_squared_error(y_test, y_pred_xgb))
    mae_xgb = mean_absolute_error(y_test, y_pred_xgb)
    r2_xgb = r2_score(y_test, y_pred_xgb)
    
    print(f"    RMSE: {rmse_xgb:.4f} nudos")
    print(f"    MAE:  {mae_xgb:.4f} nudos")
    print(f"    R²:   {r2_xgb:.4f}")
    print(f"    Tiempo: {elapsed_xgb:.1f}s")
    print(f"    Best iteration: {xgb_model.best_iteration}")
    
    resultados['xgb'] = {
        'rmse': rmse_xgb, 'mae': mae_xgb, 'r2': r2_xgb,
        'tiempo': elapsed_xgb, 'best_iter': xgb_model.best_iteration
    }
    
    # --- LightGBM ---
    print(f"\n  Entrenando LightGBM...")
    inicio = time.time()
    
    lgb_model = lgb.LGBMRegressor(
        n_estimators=500,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=10,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=-1,
    )
    
    lgb_model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        callbacks=[lgb.early_stopping(20, verbose=False)]
    )
    
    y_pred_lgb = lgb_model.predict(X_test)
    elapsed_lgb = time.time() - inicio
    
    rmse_lgb = np.sqrt(mean_squared_error(y_test, y_pred_lgb))
    mae_lgb = mean_absolute_error(y_test, y_pred_lgb)
    r2_lgb = r2_score(y_test, y_pred_lgb)
    
    print(f"    RMSE: {rmse_lgb:.4f} nudos")
    print(f"    MAE:  {mae_lgb:.4f} nudos")
    print(f"    R²:   {r2_lgb:.4f}")
    print(f"    Tiempo: {elapsed_lgb:.1f}s")
    print(f"    Best iteration: {lgb_model.best_iteration_}")
    
    resultados['lgb'] = {
        'rmse': rmse_lgb, 'mae': mae_lgb, 'r2': r2_lgb,
        'tiempo': elapsed_lgb, 'best_iter': lgb_model.best_iteration_
    }
    
    # --- Feature Importance ---
    print(f"\n  IMPORTANCIA DE FEATURES (XGBoost):")
    importances_xgb = pd.Series(
        xgb_model.feature_importances_, index=features
    ).sort_values(ascending=False)
    for feat, imp in importances_xgb.items():
        bar = '█' * int(imp / importances_xgb.max() * 30)
        print(f"    {feat:25s} {imp:>6.0f} {bar}")
    
    print(f"\n  IMPORTANCIA DE FEATURES (LightGBM):")
    importances_lgb = pd.Series(
        lgb_model.feature_importances_, index=features
    ).sort_values(ascending=False)
    for feat, imp in importances_lgb.items():
        bar = '█' * int(imp / importances_lgb.max() * 30)
        print(f"    {feat:25s} {imp:>6.0f} {bar}")
    
    # Guardar mejor modelo
    if r2_xgb >= r2_lgb:
        mejor = 'XGBoost'
        joblib.dump(xgb_model, f'{MODEL_DIR}/{nombre_modelo}_xgb.pkl')
    else:
        mejor = 'LightGBM'
        joblib.dump(lgb_model, f'{MODEL_DIR}/{nombre_modelo}_lgb.pkl')
    
    print(f"\n  Mejor modelo: {mejor}")
    
    return resultados, (xgb_model, lgb_model)

# ENTRENAR MODELOS

# Modelo 1: Features base (sin corrientes ni draft)
r1, models_1 = entrenar_y_evaluar(
    df_sample, features_m1, "baseline_base"
)

# Modelo 2: Base + Draft
r2, models_2 = entrenar_y_evaluar(
    df_sample, features_m2, "baseline_draft"
)

# Modelo 3: Base + Draft + Corrientes
r3, models_3 = entrenar_y_evaluar(
    df_sample, features_m3, "baseline_full"
)

# COMPARACIÓN FINAL
print(f"COMPARACIÓN DE MODELOS")

print(f"\n{'Modelo':<25} {'Algo':<10} {'RMSE':>8} {'MAE':>8} {'R²':>8}")

for nombre, resultado in [('Base', r1), ('Base + Draft', r2), ('Base + Draft + Corr.', r3)]:
    if resultado:
        for algo in ['xgb', 'lgb']:
            r = resultado[algo]
            algo_name = 'XGBoost' if algo == 'xgb' else 'LightGBM'
            print(f"{nombre:<25} {algo_name:<10} {r['rmse']:>8.4f} {r['mae']:>8.4f} {r['r2']:>8.4f}")

print(f"Modelos guardados en: {MODEL_DIR}/")

del df_sample
gc.collect()