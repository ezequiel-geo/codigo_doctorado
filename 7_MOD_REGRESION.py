"""
Regresión lineal múltiple (ElasticNet) con validación dejando una muestra afuera (LOSO).
Hiperparámetros por validación cruzada agrupada por muestra (GroupKFold, K = 5).
"""
import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import ElasticNetCV, enet_path
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import shap
from sklearn.inspection import PartialDependenceDisplay
from sklearn.model_selection import LeaveOneGroupOut, GroupKFold
import scipy.stats as stats
import warnings
from sklearn.pipeline import Pipeline
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings('ignore', category=ConvergenceWarning)

output_dir = "./GRAFICOS_MODELO_REG_LOSO/"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

sns.set_theme(style="whitegrid")

# 1. Carga de datos
df = pd.read_csv('param_modelo.csv', sep=';', decimal=',', encoding='utf-8-sig')
if 'Unnamed: 13' in df.columns:
    df = df.drop(columns=['Unnamed: 13'])

# 2. Variables e intervalos de alfa (10 grados)
target_col = 'R'
etiquetas_bins = ['0_10', '10_20', '20_30', '30_40', '40_50', '50_60', '60_70', '70_80', '80_90']
df['orientacion'] = pd.cut(df['alfa'], bins=[-1, 10, 20, 30, 40, 50, 60, 70, 80, 91], labels=etiquetas_bins)

cont_cols = ['e_s', 'TC', 'S_S2[mm]', 'S_S1[mm]', 'd[um]', 'theta', 'S', 'kappa', 'AR']
cat_cols = ['formacion', 'pos_estr', 'orientacion']

# 3. Variables dummy
dummies = pd.get_dummies(df[cat_cols], columns=cat_cols, drop_first=True).astype(float)
form_cols = [c for c in dummies.columns if c.startswith('formacion_')]
pos_cols = [c for c in dummies.columns if c.startswith('pos_estr_')]
orient_cols = [c for c in dummies.columns if c.startswith('orientacion_')]
columnas = cont_cols + form_cols + pos_cols + orient_cols


def imputar(df_tr, df_ap):
    """Completa los NaN de df_ap con la mediana por formación de df_tr (o la mediana global de df_tr)."""
    out = df_ap.copy()
    for col in cont_cols:
        med_f = df_tr.groupby('formacion')[col].median()
        out[col] = out[col].fillna(out['formacion'].map(med_f)).fillna(df_tr[col].median())
    return out


def matriz_X(df_tr, df_ap):
    imp = imputar(df_tr, df_ap)
    return pd.concat([imp[cont_cols], dummies.loc[df_ap.index]], axis=1)[columnas]


def ajustar_enet(X_tr, y_tr, g_tr):
    """Escalado + ElasticNetCV; alpha y l1_ratio se eligen con GroupKFold(5) por muestra."""
    cv_in = list(GroupKFold(n_splits=min(5, g_tr.nunique())).split(X_tr, y_tr, g_tr))
    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('model', ElasticNetCV(
            l1_ratio=[0.1, 0.5, 0.7, 0.9, 0.95, 0.99, 1.0],
            eps=0.01,
            cv=cv_in,
            random_state=42,
            max_iter=100000,
            tol=1e-2,
            selection='random'
        ))
    ])
    pipe.fit(X_tr, y_tr)
    return pipe


def curva_alfa(pipe, X_fila):
    """R predicho para una fila en cada intervalo de orientación (centros 5, 15, ..., 85°)."""
    X_rep = pd.concat([X_fila] * len(etiquetas_bins), ignore_index=True)
    X_rep[orient_cols] = 0.0
    for i, b in enumerate(etiquetas_bins):
        if f'orientacion_{b}' in X_rep.columns:
            X_rep.loc[i, f'orientacion_{b}'] = 1.0
    return pipe.predict(X_rep)


def validar_loso(df_sub):
    """Validación externa dejando una muestra afuera sobre df_sub."""
    pred = pd.Series(np.nan, index=df_sub.index)
    hiper, curvas = [], []
    for s in df_sub['muestra'].unique():
        te = df_sub['muestra'] == s
        tr_d, te_d = df_sub[~te], df_sub[te]
        pipe = ajustar_enet(matriz_X(tr_d, tr_d), tr_d[target_col], tr_d['muestra'])
        X_te = matriz_X(tr_d, te_d)
        pred[te_d.index] = pipe.predict(X_te)
        m = pipe.named_steps['model']
        hiper.append({'muestra': s, 'alpha': m.alpha_, 'l1_ratio': m.l1_ratio_})
        for a, r in zip(np.arange(5, 90, 10), curva_alfa(pipe, X_te.iloc[[0]])):
            curvas.append({'muestra': s, 'alfa': a, 'R_pred': r})
    return pred, pd.DataFrame(hiper), pd.DataFrame(curvas)


def metricas(y_real, y_pred):
    return {'R2': r2_score(y_real, y_pred), 'RMSE': np.sqrt(mean_squared_error(y_real, y_pred)),
            'MAE': mean_absolute_error(y_real, y_pred)}


# 4. Validación dejando una muestra afuera
mask_NL = df['formacion'].isin(['n', 'l'])
pred_todas, hip_todas, cur_todas = validar_loso(df)
pred_NL, hip_NL, cur_NL = validar_loso(df[mask_NL])

y = df[target_col]
y_pred_cv = pred_todas.values

print("=== HIPERPARÁMETROS ELEGIDOS EN CADA ITERACIÓN (entrenamiento con todas las formaciones) ===")
print(hip_todas.to_string(index=False))
print(f"\nl1_ratio más elegido: {hip_todas['l1_ratio'].mode()[0]} | alpha mediano: {hip_todas['alpha'].median():.4f}")

print("\n=== MÉTRICAS DE VALIDACIÓN DEJANDO UNA MUESTRA AFUERA (escala R) ===")
for nombre, mt in [('Entrenado con todas | evaluado en todas (43 filas)', metricas(y, pred_todas)),
                   ('Entrenado con todas | evaluado en Napostá + Lolén', metricas(y[mask_NL], pred_todas[mask_NL])),
                   ('Entrenado con Napostá + Lolén | evaluado en Napostá + Lolén', metricas(y[mask_NL], pred_NL[mask_NL]))]:
    print(f"{nombre:62s} R² = {mt['R2']:7.4f} | RMSE = {mt['RMSE']:7.4f} | MAE = {mt['MAE']:7.4f}")

df_preds = df[['estacion', 'muestra', 'formacion', 'pos_estr', 'alfa', 'R']].copy()
df_preds['R_pred_todas'] = pred_todas
df_preds['R_pred_NL'] = pred_NL.reindex(df.index)
df_preds.to_csv('predicciones_enet_loso.csv', index=False, sep=';', decimal=',')
pd.concat([cur_todas.assign(entrenamiento='todas'), cur_NL.assign(entrenamiento='NL')]) \
    .to_csv('curvas_enet_loso.csv', index=False, sep=';', decimal=',')
print("--> Guardados 'predicciones_enet_loso.csv' y 'curvas_enet_loso.csv'.")

residuos = y - y_pred_cv
mt = metricas(y, y_pred_cv)
r2, rmse, mae = mt['R2'], mt['RMSE'], mt['MAE']

# 5. Modelo final (todos los datos)
df = imputar(df, df)
X = matriz_X(df, df)
pipeline = ajustar_enet(X, y, df['muestra'])

modelo_enet = pipeline.named_steps['model']
escalador = pipeline.named_steps['scaler']

resultados = pd.DataFrame({
    'Variable_o_Interaccion': X.columns,
    'Coeficiente_Estandarizado': modelo_enet.coef_
})
hallazgos = resultados[resultados['Coeficiente_Estandarizado'] != 0].copy()
hallazgos['Impacto_Absoluto'] = hallazgos['Coeficiente_Estandarizado'].abs()
hallazgos = hallazgos.sort_values(by='Impacto_Absoluto', ascending=False)

print(f"\nl1_ratio óptimo (modelo final): {modelo_enet.l1_ratio_}")
print(f"Alpha óptimo (modelo final): {modelo_enet.alpha_:.4f}\n")
print("=== VARIABLES RETENIDAS (ELASTICNET, MODELO FINAL) ===")
print(hallazgos[['Variable_o_Interaccion', 'Coeficiente_Estandarizado']].to_string(index=False))

# R medido vs R predicho
plt.figure(figsize=(6, 5))
sns.scatterplot(x=y_pred_cv, y=y, alpha=0.8, color='steelblue')
min_val = min(y.min(), y_pred_cv.min())
max_val = max(y.max(), y_pred_cv.max())
plt.plot([min_val, max_val], [min_val, max_val], color='red', linestyle='--', linewidth=1.5, label='Ajuste Perfecto 1:1')
plt.xlabel('R Predicho (validación dejando una muestra afuera)')
plt.ylabel('R Real')
plt.title('R Real vs R Predicho (LOSO)')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "00_R_real_vs_R_predicho.png"), dpi=300)
plt.close()

# 6. Diagnóstico de los residuos
plt.figure(figsize=(6, 5))
sns.scatterplot(x=y_pred_cv, y=residuos, alpha=0.8, color='steelblue')
plt.axhline(0, color='red', linestyle='--', linewidth=1.5)
plt.xlabel('Valores Predichos (R_pred)')
plt.ylabel('Residuos (R_real - R_pred)')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "01_residuos_vs_predichos.png"), dpi=300)
plt.close()

fig, ax = plt.subplots(figsize=(6, 5))
stats.probplot(residuos, dist="norm", plot=ax)
ax.get_lines()[0].set_color('steelblue')
ax.get_lines()[1].set_color('red')
ax.get_lines()[1].set_linewidth(1.5)
ax.set_title("")
ax.set_xlabel('Cuantiles Teóricos')
ax.set_ylabel('Cuantiles Muestrales (Residuos)')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "01_qqplot_residuos.png"), dpi=300)
plt.close()

shapiro_stat, shapiro_p = stats.shapiro(residuos)
print("\n=== MÉTRICAS DE VALIDACIÓN (entrenado y evaluado con todas las formaciones) ===")
print(f"R²: {r2:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"MAE: {mae:.4f}")
print(f"Test de Shapiro-Wilk: W={shapiro_stat:.4f}, p-valor={shapiro_p:.4f}")
i_min = int(np.argmin(residuos.values))
print(f"Residuo más negativo: {residuos.iloc[i_min]:.1f} (muestra {df['muestra'].iloc[i_min]}, "
      f"alfa = {df['alfa'].iloc[i_min]}, R = {y.iloc[i_min]}, R_pred = {y_pred_cv[i_min]:.1f})")
print(f"Rango de R predicho: {y_pred_cv.min():.1f} - {y_pred_cv.max():.1f}\n")

#%%
# 7. Residuos por formación y posición estructural
df_residuos = df.copy()
df_residuos['Residuo'] = residuos

plt.figure(figsize=(9, 5))
sns.boxplot(data=df_residuos, x='formacion', y='Residuo', hue='pos_estr', palette='Set2')
plt.axhline(0, color='red', linestyle='--', linewidth=1.5)
plt.xlabel('Formación')
plt.ylabel('Residuo (R_real - R_pred)')
plt.legend(title='Posición Estructural')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "03_residuos_formacion_posicion.png"), dpi=300)
plt.close()

# 8. Coeficientes retenidos
if not hallazgos.empty:
    plt.figure(figsize=(10, max(4, len(hallazgos) * 0.45)))
    sns.barplot(data=hallazgos, x='Coeficiente_Estandarizado', y='Variable_o_Interaccion',
                hue='Variable_o_Interaccion', palette='vlag', legend=False)
    plt.axvline(0, color='black', linestyle='--', linewidth=1)
    plt.xlabel('Coeficiente Estandarizado (Impacto sobre R)')
    plt.ylabel('Variable / Interacción')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "04_coeficientes_sobrevivientes.png"), dpi=300)
    plt.close()

# 9. Trayectoria de los coeficientes
X_scaled_temp = escalador.transform(X)
alphas_path, coefs_path, _ = enet_path(X_scaled_temp, y, l1_ratio=modelo_enet.l1_ratio_)

plt.figure(figsize=(10, 6))
if not hallazgos.empty:
    idx_sobrevivientes = [list(X.columns).index(var) for var in hallazgos['Variable_o_Interaccion']]
    for idx in idx_sobrevivientes:
        plt.plot(np.log10(alphas_path), coefs_path[idx], label=X.columns[idx])
else:
    for i in range(min(10, X.shape[1])):
        plt.plot(np.log10(alphas_path), coefs_path[i], label=X.columns[i])
plt.axvline(np.log10(modelo_enet.alpha_), color='red', linestyle='--', label=f'Alpha Óptimo ({modelo_enet.alpha_:.4f})')
plt.xlabel('log10(Alpha) - Incremento de Penalización')
plt.ylabel('Coeficiente Estandarizado')
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "05_coeficientes_path_regularizacion.png"), dpi=300)
plt.close()

# 10. Sensibilidad marginal
pendientes_list = []
for p_val in ['c', 'f']:
    nombre_pos = 'Charnela' if p_val == 'c' else 'Flanco'
    dict_pendientes = {'Posicion_Estructural': nombre_pos}
    for c in cont_cols:
        coef_total = modelo_enet.coef_[list(X.columns).index(c)]
        col_p = f'{c}_x_pos_estr_{p_val}'
        if col_p in X.columns:
            coef_total += modelo_enet.coef_[list(X.columns).index(col_p)]
        dict_pendientes[c] = coef_total
    pendientes_list.append(dict_pendientes)

df_pendientes = pd.DataFrame(pendientes_list).set_index('Posicion_Estructural').round(4)
df_pendientes[df_pendientes.abs() < 1e-3] = 0.0
df_pendientes.index.name = None

plt.figure(figsize=(11, 3.8))
sns.heatmap(df_pendientes, annot=True, cmap='vlag', fmt='.2f', center=0, linewidths=1.0, linecolor='white',
            annot_kws={"size": 11}, cbar_kws={'label': r'Sensibilidad Marginal ($\partial R / \partial X$)'})
plt.ylabel('Posición Estructural', fontsize=11, labelpad=10)
plt.xticks(rotation=30, ha='right', fontsize=10)
plt.yticks(rotation=0, fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "06_heatmap_sensibilidad_marginal.png"), dpi=300, bbox_inches='tight')
plt.close()

#%%
# 11. SHAP
X_scaled_df = pd.DataFrame(X_scaled_temp, columns=X.columns)

nombres_limpios_enet = {}
for col in X.columns:
    col_lower = col.lower()
    if col_lower == 'theta':
        nombres_limpios_enet[col] = r'$\theta$'
    elif col == 'S_S2[mm]':
        nombres_limpios_enet[col] = r'$S_{S_2}$ [mm]'
    elif col == 'S_S1[mm]':
        nombres_limpios_enet[col] = r'$S_{S_1}$ [mm]'
    elif col == 'd[um]':
        nombres_limpios_enet[col] = r'$d$ [$\mu$m]'
    elif col_lower == 'e_s':
        nombres_limpios_enet[col] = r'$\bar{e}_s$'
    elif col_lower == 'kappa':
        nombres_limpios_enet[col] = r'$\kappa$'
    elif col.startswith('formacion_'):
        if 'naposta' in col_lower or col_lower.endswith('_n'):
            nombres_limpios_enet[col] = 'Fm. Napostá'
        elif 'lolen' in col_lower or col_lower.endswith('_l'):
            nombres_limpios_enet[col] = 'Fm. Lolén'
        elif 'providencia' in col_lower or col_lower.endswith('_p'):
            nombres_limpios_enet[col] = 'Fm. Providencia'
        elif 'sauce' in col_lower or 'sg' in col_lower:
            nombres_limpios_enet[col] = 'Fm. Sauce Grande'
        else:
            nombres_limpios_enet[col] = f"Fm. {col.split('_')[-1].capitalize()}"
    elif col.startswith('pos_estr_'):
        if 'f' in col.lower():
            nombres_limpios_enet[col] = 'Posición: Flanco'
        elif 'c' in col.lower():
            nombres_limpios_enet[col] = 'Posición: Charnela'
        else:
            nombres_limpios_enet[col] = 'Posición: Estructural'
    elif col.startswith('orientacion_'):
        rango_alfa = col.replace('orientacion_', '').replace('_', '-')
        nombres_limpios_enet[col] = rf'$\alpha \in [{rango_alfa}]^\circ$'
    else:
        nombres_limpios_enet[col] = col

X_scaled_display = X_scaled_df.rename(columns=nombres_limpios_enet)

explainer = shap.LinearExplainer(modelo_enet, X_scaled_display)
shap_values = explainer(X_scaled_display)

plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values, X_scaled_display, show=False)
fig = plt.gcf()
plt.xlabel("Valor SHAP")
if len(fig.axes) > 1:
    fig.axes[-1].set_ylabel("Valor de la variable")
    fig.axes[-1].set_yticklabels(['Bajo', 'Alto'])
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "07_shap_summary_plot.png"), dpi=300)
plt.close('all')

#%%
# 12. PDP e ICE
fig, ax = plt.subplots(figsize=(12, 8))
vars_pdp = [v for v in ['S_S2[mm]', 'S'] if v in X.columns]
if vars_pdp:
    PartialDependenceDisplay.from_estimator(pipeline, X, features=vars_pdp, kind='both', ax=ax)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "08_pdp_ice_variables_clave.png"), dpi=300)
    plt.close('all')

# 13. Tabla de coeficientes
sigmas = escalador.scale_
medias = escalador.mean_
coef_std = modelo_enet.coef_
coef_raw = coef_std / sigmas
intercept_std = modelo_enet.intercept_
intercept_raw = intercept_std - np.sum(coef_raw * medias)

df_coefs = pd.DataFrame({'Variable_o_Interaccion': X.columns, 'Coef_Estandarizado': coef_std,
                         'Coef_No_Estandarizado': coef_raw})
df_coefs_activos = df_coefs[df_coefs['Coef_Estandarizado'] != 0].copy()
df_coefs_activos['Impacto_Abs'] = df_coefs_activos['Coef_Estandarizado'].abs()
df_coefs_activos = df_coefs_activos.sort_values(by='Impacto_Abs', ascending=False).drop(columns=['Impacto_Abs'])
fila_intercepto = pd.DataFrame([{'Variable_o_Interaccion': '(Intercepto)', 'Coef_Estandarizado': intercept_std,
                                 'Coef_No_Estandarizado': intercept_raw}])
tabla_coeficientes = pd.concat([fila_intercepto, df_coefs_activos], ignore_index=True)
tabla_coeficientes.to_csv(os.path.join(output_dir, "tabla_coeficientes_modelo.csv"),
                          sep=';', decimal=',', index=False, encoding='utf-8-sig')
print("=== TABLA DE COEFICIENTES (MODELO FINAL) ===")
print(tabla_coeficientes.to_string(index=False))

# 14. Predicciones para Napostá y Lolén (intervalos de 10°)
alfa_centros = np.arange(5, 90, 10)


def predecir_enet_formacion(nombre_formacion):
    df_sim = pd.DataFrame(0.0, index=np.arange(9), columns=X.columns)
    mask_form = df['formacion'] == nombre_formacion
    for col in cont_cols:
        val_mediana = df.loc[mask_form, col].median()
        if pd.isna(val_mediana):
            val_mediana = df[col].median()
        df_sim[col] = val_mediana
    col_form_target = f'formacion_{nombre_formacion}'
    if col_form_target in df_sim.columns:
        df_sim[col_form_target] = 1
    for i, bin_label in enumerate(etiquetas_bins):
        if i == 0:
            continue
        col_dummy = f'orientacion_{bin_label}'
        if col_dummy in df_sim.columns:
            df_sim.loc[i, col_dummy] = 1
    return pipeline.predict(df_sim)


df_out_enet = pd.DataFrame({'alfa_center': alfa_centros,
                            'R_pred_Naposta': predecir_enet_formacion('n'),
                            'R_pred_Lolen': predecir_enet_formacion('l')})
df_out_enet.to_csv('predicciones_enet_completas.csv', index=False, sep=';', decimal=',')
print("--> Archivo 'predicciones_enet_completas.csv' guardado exitosamente.")


# 15. Dependencia parcial para Napostá y Lolén
def pdp_enet_formacion(nombre_formacion):
    mask_form = df['formacion'] == nombre_formacion
    if mask_form.sum() == 0:
        return np.zeros(len(etiquetas_bins))
    X_base = X[mask_form].copy()
    preds_promedio = []
    for bin_label in etiquetas_bins:
        X_temp = X_base.copy()
        X_temp[orient_cols] = 0
        col_activa = f'orientacion_{bin_label}'
        if col_activa in X_temp.columns:
            X_temp[col_activa] = 1
        preds_promedio.append(pipeline.predict(X_temp).mean())
    return preds_promedio


df_out_enet_pdp = pd.DataFrame({'alfa_center': alfa_centros,
                                'R_pred_Naposta': pdp_enet_formacion('n'),
                                'R_pred_Lolen': pdp_enet_formacion('l')})
df_out_enet_pdp.to_csv('predicciones_enet_pdp.csv', index=False, sep=';', decimal=',')
print("--> Archivo 'predicciones_enet_pdp.csv' guardado (Barrido Promedio).")
