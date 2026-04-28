import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
import time
import gc
import joblib
import os

# CONFIGURACIÓN
DATA_DIR = "data"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)
RANDOM_STATE = 42
TEST_SIZE = 0.2

# CARGAR DATOS
print(f"{'='*70}")
print(f"MODELO MEJORADO - XGBoost")
print(f"{'='*70}")

print(f"\nCargando datos...")
dfs = []
for mes in range(1, 13):
    df = pd.read_parquet(f'{DATA_DIR}/logs_model_{mes:02d}.parquet')
    dfs.append(df)

df_full = pd.concat(dfs, ignore_index=True)
del dfs
gc.collect()
print(f"Total pings: {len(df_full):,}")

# FILTRO: SOG > 2 nudos (eliminar buques casi detenidos)
pre_filtro = len(df_full)
df_full = df_full[df_full['SOG'] > 2]
post_filtro = len(df_full)
print(f"Filtro SOG > 2 nudos: {pre_filtro:,} → {post_filtro:,} ({post_filtro/pre_filtro*100:.1f}%)")

# FEATURE ENGINEERING AVANZADO
print(f"\nCreando features avanzadas...")

# 1. Features de interacción olas
df_full['VHM0_x_wave_angle'] = df_full['VHM0'] * np.cos(np.radians(df_full['wave_rel_angle']))
df_full['VHM0_squared'] = df_full['VHM0'] ** 2  # Resistencia crece cuadráticamente

# 2. Features de interacción viento
df_full['wind_x_angle'] = df_full['wind_speed'] * np.cos(np.radians(df_full['wind_rel_angle']))
df_full['wind_squared'] = df_full['wind_speed'] ** 2

# 3. Feature combinada olas + viento (resistencia total)
df_full['wave_wind_combined'] = df_full['VHM0'] * df_full['wind_speed']

# 4. Beaufort aproximado (escala de estado del mar)
df_full['beaufort'] = np.clip(np.round(df_full['wind_speed'] / 1.5), 0, 12)

# 5. Features del buque avanzadas
df_full['beam_draft_ratio'] = df_full['Width'] / df_full['Draft'].replace(0, np.nan)
df_full['displacement_proxy'] = df_full['Length'] * df_full['Width'] * df_full['Draft']

# 6. Categoría de ángulo de olas (proa, través, popa)
df_full['wave_sector'] = pd.cut(
    df_full['wave_rel_angle'],
    bins=[0, 45, 135, 180],
    labels=[0, 1, 2],  # 0=proa, 1=través, 2=popa
    include_lowest=True
).astype(float)

# 7. Features de interacción corrientes (donde disponible)
df_full['current_x_angle'] = (
    df_full['current_speed'] * 
    np.cos(np.radians(df_full['current_rel_angle']))
)

# 8. Mes (estacionalidad)
df_full['month'] = df_full['BaseDateTime'].dt.month

print(f"Features avanzadas creadas")

# DEFINICIÓN DE FEATURES
FEATURES_V2 = [
    # Clima - Olas (originales + derivadas)
    'VHM0', 'VTM10', 'wave_rel_angle',
    'VHM0_x_wave_angle', 'VHM0_squared',
    
    # Clima - Viento (originales + derivadas)
    'wind_speed', 'wind_rel_angle', 'wind_head_component',
    'wind_x_angle', 'wind_squared',
    
    # Combinadas clima
    'wave_wind_combined', 'beaufort',
    
    # Corrientes
    'current_speed', 'current_rel_angle',
    'current_head_component', 'current_x_angle',
    
    # Buque
    'Length', 'Width', 'Draft',
    'length_width_ratio', 'beam_draft_ratio', 'displacement_proxy',
    'is_tanker',
    
    # Ángulo categorizado
    'wave_sector',
    
    # Temporal
    'month',
]

TARGET = 'SOG'

# PREPARAR DATOS
df_clean = df_full.dropna(subset=FEATURES_V2 + [TARGET])
print(f"\nPings con datos completos: {len(df_clean):,}")

# Muestreo
MAX_SAMPLE = 8_000_000
if len(df_clean) > MAX_SAMPLE:
    df_sample = df_clean.sample(n=MAX_SAMPLE, random_state=RANDOM_STATE)
    print(f"Muestra: {MAX_SAMPLE:,} pings")
else:
    df_sample = df_clean
    print(f"Usando todos: {len(df_clean):,} pings")

del df_full, df_clean
gc.collect()

X = df_sample[FEATURES_V2]
y = df_sample[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
)
print(f"Train: {len(X_train):,} | Test: {len(X_test):,}")
print(f"Features: {len(FEATURES_V2)}")


# MODELO 1: XGBoost con más estimadores
print(f"\n{'─'*50}")
print(f"MODELO V2a: XGBoost (más estimadores)")
print(f"{'─'*50}")

inicio = time.time()
model_v2a = xgb.XGBRegressor(
    n_estimators=1500,
    max_depth=8,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=10,
    reg_alpha=0.1,
    reg_lambda=1.0,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    tree_method='hist',
    early_stopping_rounds=30,
)

model_v2a.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    verbose=False
)

y_pred_v2a = model_v2a.predict(X_test)
elapsed = time.time() - inicio

rmse = np.sqrt(mean_squared_error(y_test, y_pred_v2a))
mae = mean_absolute_error(y_test, y_pred_v2a)
r2 = r2_score(y_test, y_pred_v2a)

print(f"  RMSE: {rmse:.4f} nudos")
print(f"  MAE:  {mae:.4f} nudos")
print(f"  R²:   {r2:.4f}")
print(f"  Best iteration: {model_v2a.best_iteration}")
print(f"  Tiempo: {elapsed:.1f}s")

# MODELO 2: XGBoost con más profundidad
print(f"\n{'─'*50}")
print(f"MODELO V2b: XGBoost (más profundidad)")
print(f"{'─'*50}")

inicio = time.time()
model_v2b = xgb.XGBRegressor(
    n_estimators=1500,
    max_depth=10,
    learning_rate=0.03,
    subsample=0.7,
    colsample_bytree=0.7,
    min_child_weight=15,
    reg_alpha=0.5,
    reg_lambda=2.0,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    tree_method='hist',
    early_stopping_rounds=30,
)

model_v2b.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    verbose=False
)

y_pred_v2b = model_v2b.predict(X_test)
elapsed = time.time() - inicio

rmse_b = np.sqrt(mean_squared_error(y_test, y_pred_v2b))
mae_b = mean_absolute_error(y_test, y_pred_v2b)
r2_b = r2_score(y_test, y_pred_v2b)

print(f"  RMSE: {rmse_b:.4f} nudos")
print(f"  MAE:  {mae_b:.4f} nudos")
print(f"  R²:   {r2_b:.4f}")
print(f"  Best iteration: {model_v2b.best_iteration}")
print(f"  Tiempo: {elapsed:.1f}s")

# MODELO 3: XGBoost con learning rate bajo + muchos árboles
print(f"\n{'─'*50}")
print(f"MODELO V2c: XGBoost (lr bajo + muchos árboles)")
print(f"{'─'*50}")

inicio = time.time()
model_v2c = xgb.XGBRegressor(
    n_estimators=3000,
    max_depth=8,
    learning_rate=0.01,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=10,
    reg_alpha=0.1,
    reg_lambda=1.0,
    gamma=0.1,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    tree_method='hist',
    early_stopping_rounds=50,
)

model_v2c.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    verbose=False
)

y_pred_v2c = model_v2c.predict(X_test)
elapsed = time.time() - inicio

rmse_c = np.sqrt(mean_squared_error(y_test, y_pred_v2c))
mae_c = mean_absolute_error(y_test, y_pred_v2c)
r2_c = r2_score(y_test, y_pred_v2c)

print(f"  RMSE: {rmse_c:.4f} nudos")
print(f"  MAE:  {mae_c:.4f} nudos")
print(f"  R²:   {r2_c:.4f}")
print(f"  Best iteration: {model_v2c.best_iteration}")
print(f"  Tiempo: {elapsed:.1f}s")

# COMPARACIÓN FINAL
print(f"COMPARACIÓN DE MODELOS")
print(f"\n{'Modelo':<35} {'RMSE':>8} {'MAE':>8} {'R²':>8} {'Iter':>6}")
print(f"{'Baseline (ref: full+XGB)':<35} {'3.5739':>8} {'2.7044':>8} {'0.5197':>8} {'499':>6}")
print(f"{'V2a: más estimadores':<35} {rmse:>8.4f} {mae:>8.4f} {r2:>8.4f} {model_v2a.best_iteration:>6}")
print(f"{'V2b: más profundidad':<35} {rmse_b:>8.4f} {mae_b:>8.4f} {r2_b:>8.4f} {model_v2b.best_iteration:>6}")
print(f"{'V2c: lr bajo + muchos árboles':<35} {rmse_c:>8.4f} {mae_c:>8.4f} {r2_c:>8.4f} {model_v2c.best_iteration:>6}")

# Seleccionar el mejor
resultados = {
    'v2a': (rmse, mae, r2, model_v2a),
    'v2b': (rmse_b, mae_b, r2_b, model_v2b),
    'v2c': (rmse_c, mae_c, r2_c, model_v2c),
}

mejor_nombre = max(resultados, key=lambda k: resultados[k][2])
mejor_rmse, mejor_mae, mejor_r2, mejor_modelo = resultados[mejor_nombre]

print(f"\n  MEJOR MODELO: {mejor_nombre}")
print(f"  RMSE: {mejor_rmse:.4f} | MAE: {mejor_mae:.4f} | R²: {mejor_r2:.4f}")

# FEATURE IMPORTANCE DEL MEJOR MODELO
print(f"IMPORTANCIA DE FEATURES (Mejor modelo: {mejor_nombre})")

importances = pd.Series(
    mejor_modelo.feature_importances_, index=FEATURES_V2
).sort_values(ascending=False)

for feat, imp in importances.items():
    bar = '█' * int(imp / importances.max() * 30)
    print(f"  {feat:25s} {imp:>8.0f} {bar}")


# ANÁLISIS DE ERRORES
print(f"ANÁLISIS DE ERRORES")

y_pred_best = mejor_modelo.predict(X_test)
errores = y_test.values - y_pred_best

print(f"  Error medio:        {np.mean(errores):.4f} nudos")
print(f"  Error std:          {np.std(errores):.4f} nudos")
print(f"  Error mediano:      {np.median(errores):.4f} nudos")
print(f"  Percentil 5:        {np.percentile(errores, 5):.4f} nudos")
print(f"  Percentil 95:       {np.percentile(errores, 95):.4f} nudos")

# Error por rango de SOG
print(f"\n  ERROR POR RANGO DE SOG:")
df_error = pd.DataFrame({'SOG_real': y_test.values, 'SOG_pred': y_pred_best, 'error': errores})
bins_sog = [2, 5, 8, 10, 12, 15, 20, 30]
labels_sog = ['2-5', '5-8', '8-10', '10-12', '12-15', '15-20', '20-30']
df_error['sog_range'] = pd.cut(df_error['SOG_real'], bins=bins_sog, labels=labels_sog)

error_por_rango = df_error.groupby('sog_range').agg(
    count=('error', 'count'),
    mae=('error', lambda x: np.mean(np.abs(x))),
    rmse=('error', lambda x: np.sqrt(np.mean(x**2))),
    bias=('error', 'mean')
).round(4)
print(error_por_rango.to_string())

# GUARDAR MEJOR MODELO Y METADATA
joblib.dump(mejor_modelo, f'{MODEL_DIR}/best_model_v2.pkl')

# Guardar lista de features (necesaria para inferencia)
pd.Series(FEATURES_V2).to_csv(f'{MODEL_DIR}/features_v2.csv', index=False, header=False)

print(f"\nModelo guardado: {MODEL_DIR}/best_model_v2.pkl")
print(f"Features guardadas: {MODEL_DIR}/features_v2.csv")

del df_sample, X_train, X_test, y_train, y_test
gc.collect()