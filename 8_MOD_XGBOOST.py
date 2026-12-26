"""
XGBoost con validación dejando una muestra afuera (LOSO).
Hiperparámetros por búsqueda en grilla con validación cruzada agrupada por muestra (GroupKFold, K = 3).
"""
import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from xgboost import XGBRegressor
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import shap
import scipy.stats as stats
import warnings
import json

warnings.filterwarnings('ignore')

output_dir = "./GRAFICOS_MODELO_XGB_LOSO/"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

sns.set_theme(style="whitegrid")

# 1. Carga de datos
df = pd.read_csv('param_modelo.csv', sep=';', decimal=',', encoding='utf-8-sig')
if 'Unnamed: 13' in df.columns:
    df = df.drop(columns=['Unnamed: 13'])

# 2. Variables
target_col = 'R'
ignore_cols = ['estacion', 'muestra']
cont_cols = ['alfa', 'e_s', 'TC', 'theta', 'S_S2[mm]', 'S_S1[mm]', 'd[um]', 'S', 'kappa', 'AR']
cat_cols = ['formacion', 'pos_estr']

for col in cont_cols + [target_col]:
    df[col] = df[col].astype(str)
    df[col] = df[col].str.replace(r'\[|\]', '', regex=True)
    df[col] = df[col].str.replace(',', '.', regex=False)
    df[col] = df[col].str.strip()
    df[col] = pd.to_numeric(df[col], errors='coerce')

df = df.dropna(subset=[target_col]).reset_index(drop=True)

# 3. Variables dummy y matrices X, y
df_encoded = pd.get_dummies(df.drop(columns=ignore_cols), columns=cat_cols, drop_first=True)
form_cols = [c for c in df_encoded.columns if c.startswith('formacion_')]
pos_cols = [c for c in df_encoded.columns if c.startswith('pos_estr_')]

columnas_x = cont_cols + form_cols + pos_cols
X = df_encoded[columnas_x].copy()
X.columns = X.columns.str.replace(r'[\[\]<]', '_', regex=True)
X = X.astype(float)
y = df[target_col]
grupos = df['muestra']

# 4. Grilla de hiperparámetros
xgb_base = XGBRegressor(random_state=42, n_jobs=1)
param_grid = {
    'max_depth': [3, 5, 7],
    'learning_rate': [0.01, 0.05, 0.1],
    'n_estimators': [50, 100, 200],
    'subsample': [0.8, 1.0],
    'colsample_bytree': [0.8, 1.0],
    'reg_alpha': [0.1, 1.0],
    'reg_lambda': [0.1, 1.0]
}


def ajustar_xgb(X_tr, y_tr, g_tr):
    """Búsqueda en grilla con GroupKFold(3) por muestra."""
    gs = GridSearchCV(estimator=xgb_base, param_grid=param_grid, scoring='neg_mean_squared_error',
                      cv=GroupKFold(n_splits=3), n_jobs=-1)
    gs.fit(X_tr, y_tr, groups=g_tr)
    return gs


def validar_loso(idx):
    """Validación externa dejando una muestra afuera sobre las filas idx."""
    Xs, ys, gs_ = X.loc[idx], y.loc[idx], grupos.loc[idx]
    pred = pd.Series(np.nan, index=idx)
    hiper, curvas = [], []
    for i, s in enumerate(gs_.unique()):
        te = (gs_ == s).values
        modelo = ajustar_xgb(Xs[~te], ys[~te], gs_[~te])
        pred[Xs.index[te]] = modelo.predict(Xs[te])
        hiper.append({'muestra': s, **modelo.best_params_})
        fila = Xs[te].iloc[[0]]
        rep = pd.concat([fila] * 91, ignore_index=True)
        rep['alfa'] = np.arange(0, 91)
        for a, r in zip(rep['alfa'], modelo.predict(rep)):
            curvas.append({'muestra': s, 'alfa': a, 'R_pred': r})
        print(f"   [{i + 1:2d}/{gs_.nunique()}] {s}", flush=True)
    return pred, pd.DataFrame(hiper), pd.DataFrame(curvas)


def metricas(y_real, y_pred):
    return {'R2': r2_score(y_real, y_pred), 'RMSE': np.sqrt(mean_squared_error(y_real, y_pred)),
            'MAE': mean_absolute_error(y_real, y_pred)}


# 5. Validación dejando una muestra afuera
mask_NL = df['formacion'].isin(['n', 'l'])
print("Validación, entrenamiento con todas las formaciones:")
pred_todas, hip_todas, cur_todas = validar_loso(df.index)
print("Validación, entrenamiento con Napostá + Lolén:")
pred_NL, hip_NL, cur_NL = validar_loso(df.index[mask_NL])

y_pred_cv = pred_todas.values

df_preds = df[['estacion', 'muestra', 'formacion', 'pos_estr', 'alfa', 'R']].copy()
df_preds['R_pred_todas'] = pred_todas
df_preds['R_pred_NL'] = pred_NL.reindex(df.index)
df_preds.to_csv('predicciones_xgb_loso.csv', index=False, sep=';', decimal=',')
pd.concat([cur_todas.assign(entrenamiento='todas'), cur_NL.assign(entrenamiento='NL')]) \
    .to_csv('curvas_xgb_loso.csv', index=False, sep=';', decimal=',')
pd.concat([hip_todas.assign(entrenamiento='todas'), hip_NL.assign(entrenamiento='NL')]) \
    .to_csv(os.path.join(output_dir, 'hiperparametros_por_iteracion.csv'), index=False, sep=';', decimal=',')
print("--> Guardados 'predicciones_xgb_loso.csv' y 'curvas_xgb_loso.csv'.")

# 6. Métricas
mt = metricas(y, y_pred_cv)
r2, rmse, mae = mt['R2'], mt['RMSE'], mt['MAE']
print("\n=== MÉTRICAS DE VALIDACIÓN DEJANDO UNA MUESTRA AFUERA (escala R) ===")
for nombre, m_ in [('Entrenado con todas | evaluado en todas', mt),
                   ('Entrenado con todas | evaluado en Napostá + Lolén', metricas(y[mask_NL], pred_todas[mask_NL])),
                   ('Entrenado con Napostá + Lolén | evaluado en Napostá + Lolén', metricas(y[mask_NL], pred_NL[mask_NL]))]:
    print(f"{nombre:62s} R² = {m_['R2']:7.4f} | RMSE = {m_['RMSE']:7.4f} | MAE = {m_['MAE']:7.4f}")
residuos = y - y_pred_cv
w, p = stats.shapiro(residuos)
print(f"Test de Shapiro-Wilk (residuos, todas): W={w:.4f}, p-valor={p:.4f}\n")

plt.figure(figsize=(6, 5))
sns.scatterplot(x=y_pred_cv, y=y, alpha=0.8, color='steelblue')
min_val = min(y.min(), y_pred_cv.min())
max_val = max(y.max(), y_pred_cv.max())
plt.plot([min_val, max_val], [min_val, max_val], color='red', linestyle='--', linewidth=1.5, label='Ajuste Perfecto 1:1')
plt.xlabel('R Predicho (validación dejando una muestra afuera)')
plt.ylabel('R Real')
plt.title('R Real vs R Predicho (XGBoost, LOSO)')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "01_R_real_vs_R_predicho.png"), dpi=300)
plt.close()

# 7. Modelo final (todos los datos)
model_grid = ajustar_xgb(X, y, grupos)
mejor_modelo_xgb = model_grid.best_estimator_

print("=== MEJORES HIPERPARÁMETROS (MODELO FINAL, TODOS LOS DATOS) ===")
for param, value in model_grid.best_params_.items():
    print(f"{param}: {value}")
print("\nHiperparámetros más elegidos en las iteraciones (todas):")
for c in param_grid:
    print(f"   {c}: {hip_todas[c].value_counts().to_dict()}")
print()

#%%
# Compatibilidad entre SHAP y XGBoost (base_score)
original_json_loads = json.loads


def custom_json_loads(*args, **kwargs):
    res = original_json_loads(*args, **kwargs)
    if isinstance(res, dict) and "learner" in res:
        try:
            base_score = res["learner"]["learner_model_param"]["base_score"]
            if isinstance(base_score, str) and base_score.startswith('[') and base_score.endswith(']'):
                res["learner"]["learner_model_param"]["base_score"] = base_score.strip('[]')
            elif isinstance(base_score, list):
                res["learner"]["learner_model_param"]["base_score"] = str(base_score[0])
        except Exception:
            pass
    return res


json.loads = custom_json_loads
shap_values = None
try:
    explainer = shap.TreeExplainer(mejor_modelo_xgb)
    shap_values = explainer(X)
    shap_vals_array = shap_values.values if hasattr(shap_values, 'values') else shap_values

    nombres_limpios = {}
    for col in X.columns:
        col_lower = col.lower()
        if col == 'alfa':
            nombres_limpios[col] = r'$\alpha$'
        elif col == 'theta':
            nombres_limpios[col] = r'$\theta$'
        elif 's_s2' in col_lower:
            nombres_limpios[col] = r'$S_{S_2}$ [mm]'
        elif 's_s1' in col_lower:
            nombres_limpios[col] = r'$S_{S_1}$ [mm]'
        elif 'd_um_' in col_lower or col_lower == 'd':
            nombres_limpios[col] = r'$d$ [$\mu$m]'
        elif 'e_s' in col_lower:
            nombres_limpios[col] = r'$\bar{e}_s$'
        elif 'kappa' in col_lower:
            nombres_limpios[col] = r'$\kappa$'
        elif 'formacion' in col_lower:
            if '_p' in col_lower or 'providencia' in col_lower:
                nombres_limpios[col] = 'Fm. Providencia'
            elif '_n' in col_lower or 'napost' in col_lower:
                nombres_limpios[col] = 'Fm. Napostá'
            elif '_l' in col_lower or 'lolen' in col_lower:
                nombres_limpios[col] = 'Fm. Lolén'
            elif '_sg' in col_lower or 'sauce' in col_lower:
                nombres_limpios[col] = 'Fm. Sauce Grande'
            else:
                nombres_limpios[col] = col
        elif 'pos_estr' in col_lower:
            if '_f' in col_lower or 'flanco' in col_lower:
                nombres_limpios[col] = 'Posición: Flanco'
            elif '_c' in col_lower or 'charnela' in col_lower:
                nombres_limpios[col] = 'Posición: Charnela'
            else:
                nombres_limpios[col] = 'Posición: Estructural'
        else:
            nombres_limpios[col] = col

    X_display = X.rename(columns=nombres_limpios)

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_vals_array, X_display, show=False)
    fig = plt.gcf()
    plt.xlabel("Valor SHAP")
    if len(fig.axes) > 1:
        cax = fig.axes[-1]
        cax.set_ylabel("Valor de la variable")
        cax.set_yticks([0, 1])
        cax.set_yticklabels(['Bajo', 'Alto'])
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "02_shap_summary_plot.png"), dpi=300)
    plt.close('all')

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_vals_array, X_display, plot_type="bar", show=False)
    plt.xlabel("Valor SHAP medio absoluto")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "03_shap_bar_plot.png"), dpi=300)
    plt.close('all')

    imp = pd.Series(np.abs(shap_vals_array).mean(0), index=X.columns).sort_values(ascending=False)
    print("=== IMPORTANCIA SHAP MEDIA ABSOLUTA (MODELO FINAL) ===")
    print(imp.round(3).to_string())
    imp.to_csv(os.path.join(output_dir, 'importancia_shap.csv'), sep=';', decimal=',')
except Exception as e:
    print(f"Aviso SHAP omitido: {e}")

json.loads = original_json_loads

#%%
# 8. Predicciones para Napostá y Lolén
alfa_vals = np.arange(0, 91)


def predecir_para_formacion(nombre_formacion):
    mask = df['formacion'] == nombre_formacion
    X_form_base = X[mask].median(axis=0) if mask.sum() > 0 else X.median(axis=0)
    predicciones = []
    for a in alfa_vals:
        row_test = X_form_base.copy()
        row_test['alfa'] = a
        df_pred = pd.DataFrame([row_test], columns=mejor_modelo_xgb.feature_names_in_)
        predicciones.append(mejor_modelo_xgb.predict(df_pred)[0])
    return predicciones


df_out_xgb = pd.DataFrame({'alfa': alfa_vals,
                           'R_pred_Naposta': predecir_para_formacion('n'),
                           'R_pred_Lolen': predecir_para_formacion('l')})
df_out_xgb.to_csv('predicciones_xgb_completas.csv', index=False, sep=';', decimal=',')

# 9. Dependencia parcial para Napostá y Lolén
alfa_centros_pdp = np.arange(5, 90, 10)


def pdp_xgb_formacion(nombre_formacion):
    mask = df['formacion'] == nombre_formacion
    X_base = X[mask].copy() if mask.sum() > 0 else X.copy()
    preds_promedio = []
    for a in alfa_centros_pdp:
        X_temp = X_base.copy()
        X_temp['alfa'] = a
        preds_promedio.append(mejor_modelo_xgb.predict(X_temp).mean())
    return preds_promedio


df_out_xgb_pdp = pd.DataFrame({'alfa_center': alfa_centros_pdp,
                               'R_pred_Naposta': pdp_xgb_formacion('n'),
                               'R_pred_Lolen': pdp_xgb_formacion('l')})
df_out_xgb_pdp.to_csv('predicciones_xgb_pdp.csv', index=False, sep=';', decimal=',')
print("--> Archivos de salida XGBoost generados correctamente.")

#%%
# 10. Interacciones
from sklearn.inspection import PartialDependenceDisplay

if shap_values is not None:
    shap_vals_array = shap_values.values if hasattr(shap_values, 'values') else shap_values

    plt.figure(figsize=(8, 6))
    shap.dependence_plot("alfa", shap_vals_array, X, interaction_index="theta", show=False,
                         cmap=plt.get_cmap("coolwarm"))
    plt.xlabel(r"$\alpha$")
    plt.ylabel("Valor SHAP")
    fig = plt.gcf()
    if len(fig.axes) > 1:
        fig.axes[-1].set_ylabel(r"$\theta$")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "04_shap_dependence_alfa_theta.png"), dpi=300)
    plt.close('all')

    plt.figure(figsize=(8, 6))
    shap.dependence_plot("alfa", shap_vals_array, X, interaction_index="S_S2_mm_", show=False,
                         cmap=plt.get_cmap("viridis"))
    plt.xlabel(r"$\alpha$")
    plt.ylabel("Valor SHAP")
    fig = plt.gcf()
    if len(fig.axes) > 1:
        fig.axes[-1].set_ylabel(r"$S_{S_2}$ [mm]")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "05_shap_dependence_alfa_S_S2.png"), dpi=300)
    plt.close('all')

fig, ax = plt.subplots(figsize=(10, 6))
PartialDependenceDisplay.from_estimator(mejor_modelo_xgb, X, features=['alfa'], kind='individual', subsample=50,
                                        ax=ax, line_kw={"color": "black", "alpha": 0.2, "linewidth": 1})
ax.set_xlabel(r"$\alpha$")
ax.set_ylabel("Predicción de Resistencia (R)")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "06_ice_plot_alfa.png"), dpi=300)
plt.close('all')

alfa_rango = np.linspace(X['alfa'].min(), X['alfa'].max(), 50)
theta_rango = np.linspace(X['theta'].min(), X['theta'].max(), 50)
A, T = np.meshgrid(alfa_rango, theta_rango)
X_base = X.median().to_dict()
grilla = pd.DataFrame([X_base] * A.size, columns=X.columns)
grilla['alfa'] = A.ravel()
grilla['theta'] = T.ravel()
Z = mejor_modelo_xgb.predict(grilla).reshape(A.shape)

fig, ax = plt.subplots(figsize=(8, 6))
contorno = ax.contourf(A, T, Z, levels=20, cmap='inferno')
cbar = plt.colorbar(contorno)
cbar.set_label('Predicción de Resistencia (R)')
ax.set_xlabel(r"$\alpha$")
ax.set_ylabel(r"$\theta$")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "07_pdp_2d_alfa_theta.png"), dpi=300)
plt.close('all')
