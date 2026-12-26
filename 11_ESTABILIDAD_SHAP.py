"""
Estabilidad de la importancia SHAP en ElasticNet y XGBoost.

En cada iteración de la validación dejando una muestra afuera se calcula la importancia SHAP media absoluta
de cada variable sobre los datos de entrenamiento. Los hiperparámetros de XGBoost de cada iteración se leen
de la salida de 8_MOD_XGBOOST.py.
"""
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import shap
from scipy.stats import spearmanr
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNetCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

warnings.filterwarnings('ignore', category=ConvergenceWarning)
warnings.filterwarnings('ignore')

TOP = (3, 5)
NOMBRES = {'e_s': r'$\bar{e}_s$', 'TC': '$TC$', 'S_S2[mm]': '$S_{S_2}$', 'S_S1[mm]': '$S_{S_1}$',
           'S_S2_mm_': '$S_{S_2}$', 'S_S1_mm_': '$S_{S_1}$', 'd[um]': '$d$', 'd_um_': '$d$', 'theta': r'$\theta$',
           'S': '$S$', 'kappa': r'$\kappa$', 'AR': '$AR$', 'alfa': r'$\alpha$',
           'formacion_n': 'Fm. Napostá', 'formacion_p': 'Fm. Providencia', 'formacion_sg': 'Fm. Sauce Grande',
           'pos_estr_f': 'Posición: Flanco'}


def nombre(c):
    if c.startswith('orientacion_'):
        return r'$\alpha$ ' + c.replace('orientacion_', '').replace('_', '-') + '°'
    return NOMBRES.get(c, c)


# 1. ElasticNet
df = pd.read_csv('param_modelo.csv', sep=';', decimal=',', encoding='utf-8-sig')
etiquetas_bins = ['0_10', '10_20', '20_30', '30_40', '40_50', '50_60', '60_70', '70_80', '80_90']
df['orientacion'] = pd.cut(df['alfa'], bins=[-1, 10, 20, 30, 40, 50, 60, 70, 80, 91], labels=etiquetas_bins)
cont_cols = ['e_s', 'TC', 'S_S2[mm]', 'S_S1[mm]', 'd[um]', 'theta', 'S', 'kappa', 'AR']
cat_cols = ['formacion', 'pos_estr', 'orientacion']
dummies = pd.get_dummies(df[cat_cols], columns=cat_cols, drop_first=True).astype(float)
columnas = cont_cols + [c for c in dummies.columns]


def imputar(df_tr, df_ap):
    out = df_ap.copy()
    for col in cont_cols:
        med_f = df_tr.groupby('formacion')[col].median()
        out[col] = out[col].fillna(out['formacion'].map(med_f)).fillna(df_tr[col].median())
    return out


def matriz_X(df_tr, df_ap):
    return pd.concat([imputar(df_tr, df_ap)[cont_cols], dummies.loc[df_ap.index]], axis=1)[columnas]


def ajustar_enet(X_tr, y_tr, g_tr):
    cv_in = list(GroupKFold(n_splits=min(5, g_tr.nunique())).split(X_tr, y_tr, g_tr))
    pipe = Pipeline([('scaler', StandardScaler()),
                     ('model', ElasticNetCV(l1_ratio=[0.1, 0.5, 0.7, 0.9, 0.95, 0.99, 1.0], eps=0.01, cv=cv_in,
                                            random_state=42, max_iter=100000, tol=1e-2, selection='random'))])
    pipe.fit(X_tr, y_tr)
    return pipe


def resumen_fold(sv, Xv, cols):
    """importancia media absoluta y sentido del efecto (Spearman entre valor de la variable y su SHAP)."""
    imp = np.abs(sv).mean(0)
    signo = []
    for j in range(Xv.shape[1]):
        x, s = Xv[:, j], sv[:, j]
        ok = ~np.isnan(x)
        if np.nanstd(x[ok]) == 0 or np.std(s[ok]) == 0:
            signo.append(np.nan)
        else:
            signo.append(np.sign(spearmanr(x[ok], s[ok])[0]))
    return pd.DataFrame({'variable': cols, 'imp': imp, 'signo': signo})


filas = []
for s in df['muestra'].unique():
    tr = df[df['muestra'] != s]
    X_tr = matriz_X(tr, tr)
    pipe = ajustar_enet(X_tr, tr['R'], tr['muestra'])
    Xs = pd.DataFrame(pipe.named_steps['scaler'].transform(X_tr), columns=columnas)
    sv = shap.LinearExplainer(pipe.named_steps['model'], Xs)(Xs).values
    r = resumen_fold(sv, X_tr.values.astype(float), columnas)
    r['retenida'] = pipe.named_steps['model'].coef_ != 0
    r['modelo'], r['muestra'] = 'ElasticNet', s
    filas.append(r)
print("ElasticNet: 20 iteraciones listas", flush=True)

# 2. XGBoost
dx = pd.read_csv('param_modelo.csv', sep=';', decimal=',', encoding='utf-8-sig')
cont_x = ['alfa', 'e_s', 'TC', 'theta', 'S_S2[mm]', 'S_S1[mm]', 'd[um]', 'S', 'kappa', 'AR']
dx = dx.dropna(subset=['R']).reset_index(drop=True)
enc = pd.get_dummies(dx.drop(columns=['estacion', 'muestra']), columns=['formacion', 'pos_estr'], drop_first=True)
cols_x = cont_x + [c for c in enc.columns if c.startswith('formacion_')] + [c for c in enc.columns if c.startswith('pos_estr_')]
X = enc[cols_x].copy()
X.columns = X.columns.str.replace(r'[\[\]<]', '_', regex=True)
X = X.astype(float)
y = dx['R']

hip = pd.read_csv('GRAFICOS_MODELO_XGB_LOSO/hiperparametros_por_iteracion.csv', sep=';', decimal=',')
hip = hip[hip['entrenamiento'] == 'todas'].set_index('muestra')
enteros = ['max_depth', 'n_estimators']

# Compatibilidad entre SHAP y XGBoost (base_score)
_loads = json.loads


def _loads_parche(*a, **k):
    res = _loads(*a, **k)
    if isinstance(res, dict) and 'learner' in res:
        try:
            b = res['learner']['learner_model_param']['base_score']
            if isinstance(b, str) and b.startswith('['):
                res['learner']['learner_model_param']['base_score'] = b.strip('[]')
            elif isinstance(b, list):
                res['learner']['learner_model_param']['base_score'] = str(b[0])
        except Exception:
            pass
    return res


json.loads = _loads_parche
for s in dx['muestra'].unique():
    tr = (dx['muestra'] != s).values
    p = {k: (int(v) if k in enteros else float(v)) for k, v in hip.loc[s].drop('entrenamiento').items()}
    m = XGBRegressor(random_state=42, n_jobs=1, **p).fit(X[tr], y[tr])
    sv = shap.TreeExplainer(m)(X[tr]).values
    r = resumen_fold(sv, X[tr].values, list(X.columns))
    r['retenida'] = np.nan
    r['modelo'], r['muestra'] = 'XGBoost', s
    filas.append(r)
json.loads = _loads
print("XGBoost: 20 iteraciones listas", flush=True)

# 3. Resumen
todo = pd.concat(filas, ignore_index=True)
todo['imp_rel'] = todo['imp'] / todo.groupby(['modelo', 'muestra'])['imp'].transform('sum') * 100
todo['posicion'] = todo.groupby(['modelo', 'muestra'])['imp'].rank(ascending=False, method='min')

res = (todo.groupby(['modelo', 'variable'])
       .agg(imp_media=('imp', 'mean'), imp_desvio=('imp', 'std'), pct_del_total=('imp_rel', 'mean'),
            posicion_mediana=('posicion', 'median'),
            pct_top3=('posicion', lambda v: 100 * np.mean(v <= TOP[0])),
            pct_top5=('posicion', lambda v: 100 * np.mean(v <= TOP[1])),
            pct_efecto_positivo=('signo', lambda v: 100 * np.mean(v.dropna() > 0) if v.notna().any() else np.nan),
            pct_retenida=('retenida', lambda v: 100 * np.nanmean(v.astype(float)) if v.notna().any() else np.nan))
       .reset_index().sort_values(['modelo', 'posicion_mediana', 'imp_media'], ascending=[True, True, False]))
res.to_csv('estabilidad_shap.csv', index=False, sep=';', decimal=',')

# Tabla LaTeX
FILAS_TEX = [('TC', 'TC', '$TC$'), ('S_S2[mm]', 'S_S2_mm_', '$S_{S_2}$'), ('formacion_n', 'formacion_n', 'Formación Napostá'),
             ('pos_estr_f', 'pos_estr_f', 'Posición: flanco'), ('AR', 'AR', '$AR$'), ('kappa', 'kappa', r'$\kappa$'),
             (None, 'alfa', r'Orientación de la carga ($\alpha$)$^{*}$'), ('e_s', 'e_s', r'$\bar{e}_s$'),
             ('theta', 'theta', r'$\theta$'), ('S', 'S', '$S$')]


def celda_signo(r):
    if r is None or pd.isna(r['pct_efecto_positivo']):
        return '--'
    p_ = r['pct_efecto_positivo']
    return '$+$' if p_ == 100 else ('$-$' if p_ == 0 else f"$\\pm$ ({p_:.0f}\\,\\% $+$)")


def fila(mdl, v):
    if v is None:
        return None
    t = res[(res.modelo == mdl) & (res.variable == v)]
    return None if t.empty else t.iloc[0]


with open('tabla_estabilidad_shap.tex', 'w', encoding='utf-8') as f:
    f.write("\\begin{table}[htbp]\n\t\\centering\n\t\\small\n\t\\setlength{\\tabcolsep}{4pt}\n"
            "\t\\caption{Estabilidad de la importancia SHAP en las 20 iteraciones de la validación dejando una muestra "
            "afuera (modelos entrenados con las cuatro formaciones). Se indica el porcentaje de iteraciones en que cada "
            "variable quedó entre las tres más importantes, el porcentaje en que ElasticNet la retuvo (coeficiente no nulo) "
            "y el sentido de su efecto sobre $R$ ($+$: directo y $-$: inverso en todas las iteraciones en que actuó; "
            "$\\pm$: variable). $^{*}$En ElasticNet, $\\alpha$ ingresa como intervalos de $10^{\\circ}$, ninguno de los "
            "cuales quedó entre las tres variables más importantes.}\n\t\\label{tab:estabilidad_shap}\n"
            "\t\\begin{tabular}{lccccc}\n\t\t\\toprule\n"
            "\t\t & \\multicolumn{3}{c}{\\textbf{ElasticNet}} & \\multicolumn{2}{c}{\\textbf{XGBoost}} \\\\\n"
            "\t\t\\cmidrule(lr){2-4} \\cmidrule(lr){5-6}\n"
            "\t\t\\textbf{Variable} & \\textbf{3 primeras} & \\textbf{Retenida} & \\textbf{Efecto} & "
            "\\textbf{3 primeras} & \\textbf{Efecto} \\\\\n\t\t\\midrule\n")
    for v_e, v_x, nom in FILAS_TEX:
        re_, rx = fila('ElasticNet', v_e), fila('XGBoost', v_x)
        e3 = f"{re_['pct_top3']:.0f}\\,\\%" if re_ is not None else '0\\,\\%'
        er = f"{re_['pct_retenida']:.0f}\\,\\%" if re_ is not None else '--'
        x3 = f"{rx['pct_top3']:.0f}\\,\\%" if rx is not None else '--'
        f.write(f"\t\t{nom} & {e3} & {er} & {celda_signo(re_)} & {x3} & {celda_signo(rx)} \\\\\n")
    f.write("\t\t\\bottomrule\n\t\\end{tabular}\n\\end{table}\n")
pd.set_option('display.width', 200)
for mdl in ['ElasticNet', 'XGBoost']:
    print(f"\n=== {mdl}: importancia SHAP en las 20 iteraciones (entrenamiento sin una muestra) ===")
    t = res[res.modelo == mdl].drop(columns='modelo')
    if mdl == 'XGBoost':
        t = t.drop(columns='pct_retenida')
    print(t.round(2).to_string(index=False))

# 4. Figura
fig, axs = plt.subplots(1, 2, figsize=(13, 7.5))
for ax, mdl in zip(axs, ['ElasticNet', 'XGBoost']):
    t = res[res.modelo == mdl].sort_values('pct_del_total', ascending=True)
    t = t[t.pct_del_total > 0.05]
    datos = [todo[(todo.modelo == mdl) & (todo.variable == v)]['imp_rel'].values for v in t.variable]
    ax.boxplot(datos, vert=False, widths=0.6, patch_artist=True,
               boxprops=dict(facecolor='#9ec5f4', edgecolor='#184f95'), medianprops=dict(color='black', lw=1.5),
               whiskerprops=dict(color='#184f95'), capprops=dict(color='#184f95'),
               flierprops=dict(marker='o', ms=3, mfc='#184f95', mec='none', alpha=0.6))
    ax.set_yticks(range(1, len(t) + 1))
    ax.set_yticklabels([f"{nombre(v)}  ({p:.0f}%)" for v, p in zip(t.variable, t.pct_top3)], fontsize=9.5)
    ax.set_xlabel('Importancia SHAP relativa [% del total]')
    ax.set_title(mdl, loc='left', fontweight='bold')
    ax.grid(True, axis='x', linestyle=':', alpha=0.6)
    for sp in ['top', 'right']:
        ax.spines[sp].set_visible(False)
fig.text(0.5, 0.01, 'Entre paréntesis: porcentaje de las 20 iteraciones en que la variable quedó entre las tres más '
         'importantes.', ha='center', fontsize=9.5)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig('Estab_SHAP.png', dpi=300)
plt.close(fig)
print("\nGuardados: estabilidad_shap.csv, tabla_estabilidad_shap.tex, Estab_SHAP.png")
