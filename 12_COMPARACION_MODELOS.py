"""
Comparación del modelo físico, ElasticNet, XGBoost y el modelo híbrido (Napostá y Lolén), con validación
dejando una muestra afuera.

Usa las salidas de 4_MODELO_PLAST.py, 7_MOD_REGRESION.py, 8_MOD_XGBOOST.py y 10_MOD_HIBRIDO.py, que deben
estar en la misma carpeta.
"""
import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

# 'NL': ElasticNet y XGBoost entrenados con Napostá y Lolén; 'todas': con las cuatro formaciones
VERSION_ML = 'NL'


def _importar(nombre, archivo):
    spec = importlib.util.spec_from_file_location(nombre, archivo)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


hib = _importar('hibrido', '10_MOD_HIBRIDO.py')
plast = _importar('plast', '4_MODELO_PLAST.py')
CAL = json.load(open('calibracion_final.json', encoding='utf-8'))
datos = hib.cargar_datos()
cal_n, cal_l = CAL['N'], CAL['L']

COL = {'base': '#9a9a9a', 'fis': '#2c3e50', 'enet': 'forestgreen', 'xgb': 'firebrick', 'hib': '#8e44ad'}
NOM = {'base': 'Media por formación', 'fis': 'Modelo físico', 'enet': 'ElasticNet', 'xgb': 'XGBoost',
       'hib': 'Modelo híbrido'}
COL_FORM = {'n': '#2a78d6', 'l': '#eb6834'}
NOM_FORM = {'n': 'Napostá', 'l': 'Lolén'}
plt.rcParams.update({'font.size': 10, 'axes.titlesize': 11})


# UCS vs α: datos de campo y modelos
def figuras_alfa_ucs():
    """UCS vs α por formación: campo + modelo de plasticidad (IC 95 %) + híbrido (+ ElasticNet y XGBoost)."""
    nombre_final = json.load(open('config_final_ic.json'))['config']
    todo = hib.tensores(datos, datos)
    final = hib.entrenar(cal_n, cal_l, todo, **hib.GRID[nombre_final])
    alphas = np.linspace(0, 90, 91)
    x_cat = lambda a: (np.asarray(a) - 5) / 10.0

    for K, fm, col_ml in [('N', 'n', 'R_pred_Naposta'), ('L', 'l', 'R_pred_Lolen')]:
        cfg = plast.FORMACIONES[K]
        c = CAL[K]
        simu = plast.SimuladorLeroySassi(c['E_repr'], c['nu'])
        pm, ps2, ps1 = c['matriz'], c['s2'], c['s1']
        delta, eps = cfg['delta'], c['eps_ucs']
        coef_a, exp_b = c['correlacion_R']['a'], c['correlacion_R']['b']
        ucs_fis = np.array([simu.ucs(pm, ps2, ps1, a, a + delta, eps) for a in alphas])

        # banda del IC 95 %
        arch_rep = f'bootstrap_replicas_{K}.csv'
        if os.path.exists(arch_rep):
            rep_b = pd.read_csv(arch_rep)
            curvas = np.array([[simu.ucs(*plast.vector_a_params(f[plast.ETIQUETAS].to_numpy()), a, a + delta, eps)
                                for a in alphas] for _, f in rep_b.iterrows()])
            banda = (np.nanpercentile(curvas, 2.5, axis=0), np.nanpercentile(curvas, 97.5, axis=0))
        else:
            ic = c['ucs_alfa_IC95']
            a10 = np.array(sorted(int(k) for k in ic))
            banda = (np.interp(alphas, a10, [ic[str(a)][0] for a in a10]),
                     np.interp(alphas, a10, [ic[str(a)][1] for a in a10]))

        # híbrido final con los atributos medianos de la formación
        muestras_f = datos[datos.f == fm].drop_duplicates('muestra')
        tipo = muestras_f.iloc[[0]].copy()
        for v in ['TC', 'S', 'e_s', 'S_S2[mm]', 'S_S1[mm]']:
            tipo[v] = muestras_f[v].median()
        tipo['theta'] = delta
        tipo['mS2'], tipo['mS1'] = True, True
        rep = pd.concat([tipo] * len(alphas), ignore_index=True)
        rep['alfa'] = alphas
        with torch.no_grad():
            ucs_hib = hib.correr(final, hib.tensores(datos, rep)).numpy()
            P = final.valores(*[hib.tensores(datos, tipo)[k] for k in ('xM', 'xS2', 'xS1')],
                              hib.tensores(datos, tipo)['form'])
        print(f"{cfg['nombre']}: parámetros efectivos del híbrido final (atributos medianos): "
              + ", ".join(f"{p}_{s} = {float(P[(p, s)][0]):.1f}" for s in ('M', 'S2', 'S1') for p in ('c1', 'c2')))
        print(f"   UCS a α = 0/30/60/90: física " + "/".join(f"{ucs_fis[int(a)]:.0f}" for a in (0, 30, 60, 90))
              + " | híbrido " + "/".join(f"{ucs_hib[int(a)]:.0f}" for a in (0, 30, 60, 90)) + " MPa"
              + f" | rango α: física {np.nanmin(ucs_fis):.0f}-{np.nanmax(ucs_fis):.0f}, híbrido {ucs_hib.min():.0f}-{ucs_hib.max():.0f}")
        for v in cfg['lab_validacion']:
            a = int(v['alfa'])
            print(f"   {v['id']} (α = {a}°): ensayos {np.mean(v['ucs']):.1f} MPa [{min(v['ucs'])}-{max(v['ucs'])}] | "
                  f"física {ucs_fis[a]:.1f} | híbrido {ucs_hib[a]:.1f} MPa")
        alfa_c, r_c = plast.cargar_campo(K)
        u_c = coef_a * r_c ** exp_b
        med = pd.Series(u_c).groupby(np.minimum(alfa_c // 10, 8)).median()
        print(f"   Campo (n = {len(r_c)}): mediana de UCS por intervalo {med.min():.0f}-{med.max():.0f} MPa")

        ml = {}
        if os.path.exists('predicciones_enet_completas.csv') and os.path.exists('predicciones_xgb_completas.csv'):
            de = pd.read_csv('predicciones_enet_completas.csv', sep=';', decimal=',')
            dx = pd.read_csv('predicciones_xgb_completas.csv', sep=';', decimal=',')
            ml = {'enet': (de['alfa_center'].values, coef_a * de[col_ml].values ** exp_b),
                  'xgb': (dx['alfa'].values, coef_a * dx[col_ml].values ** exp_b)}

        for variante in ['hibrido', 'todos']:
            if variante == 'todos' and not ml:
                continue
            fig, ax = plt.subplots(figsize=(10, 6))
            plast.boxplot_campo(ax, K, coef_a, exp_b, cfg.get('color_campo', '#6b9ac4'))
            ax.fill_between(x_cat(alphas), banda[0], banda[1], color=COL['fis'], alpha=0.15, zorder=5)
            ax.plot(x_cat(alphas), ucs_fis, color=COL['fis'], lw=2.5, zorder=10)
            ax.plot(x_cat(alphas), ucs_hib, color=COL['hib'], lw=2.5, zorder=11)
            if variante == 'todos':
                ax.plot(x_cat(ml['enet'][0]), ml['enet'][1], color=COL['enet'], lw=2, marker='s', ms=5, ls='--', zorder=9)
                ax.plot(x_cat(ml['xgb'][0]), ml['xgb'][1], color=COL['xgb'], lw=2, zorder=9)
            plast.puntos_validacion(ax, cfg, x_cat)
            ax.set_xlim(-0.5, 8.5)
            ax.set_xlabel(r"Orientación de la carga $\alpha$ [°]", fontsize=11, fontweight='bold')
            ax.set_ylabel("Resistencia a la compresión uniaxial (UCS) [MPa]", fontsize=11, fontweight='bold')
            ax.grid(True, axis='y', linestyle='--', alpha=0.7)
            plast.eje_r(ax, coef_a, exp_b)
            hs = [Line2D([0], [0], color=COL['fis'], lw=2.5), Line2D([0], [0], color=COL['hib'], lw=2.5)]
            ls = ['Modelo de plasticidad', 'Modelo híbrido']
            if variante == 'todos':
                hs += [Line2D([0], [0], color=COL['enet'], lw=2, marker='s', ls='--'), Line2D([0], [0], color=COL['xgb'], lw=2)]
                ls += ['ElasticNet', 'XGBoost']
            hs.append(mpatches.Patch(facecolor=cfg.get('color_campo', '#6b9ac4'), edgecolor='black', linewidth=1.2))
            ls.append('Datos de campo (R)')
            if cfg['lab_validacion']:
                hs.append(Line2D([0], [0], marker='D', color='darkorange', mec='black', ls='none'))
                ls.append('Laboratorio (validación)')
            hs.append(mpatches.Patch(facecolor=COL['fis'], alpha=0.15))
            ls.append('IC 95 % del modelo de plasticidad')
            ax.legend(hs, ls, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=True, edgecolor='black')
            plt.tight_layout()
            nombre = f"Comp4_Alfa_vs_UCS_hibrido_{K}.png" if variante == 'hibrido' else f"Comp5_Alfa_vs_UCS_todos_{K}.png"
            plt.savefig(nombre, dpi=300)
            plt.close()
            print(f"   Guardada: {nombre}")


if '--solo-alfa' in sys.argv:      # solo la figura UCS vs α
    figuras_alfa_ucs()
    sys.exit(0)

# 1. Predicciones por medición
h = pd.read_csv('resultados_hibrido_plast_ic_loso.csv', sep=';', decimal=',')
h = h[['muestra', 'f', 'alfa', 'R', 'theta', 'R_baseline', 'R_fisica', 'R_hibrido_anidado']
      + [c for c in h.columns if c.startswith('R_λM=')]]
e = pd.read_csv('predicciones_enet_loso.csv', sep=';', decimal=',')
x = pd.read_csv('predicciones_xgb_loso.csv', sep=';', decimal=',')
clave = ['muestra', 'alfa', 'R']
assert not h.duplicated(clave).any()
df = (h.merge(e[clave + ['R_pred_todas', 'R_pred_NL']].rename(columns={'R_pred_todas': 'enet_todas', 'R_pred_NL': 'enet_NL'}),
              on=clave, how='left', validate='1:1')
       .merge(x[clave + ['R_pred_todas', 'R_pred_NL']].rename(columns={'R_pred_todas': 'xgb_todas', 'R_pred_NL': 'xgb_NL'}),
              on=clave, how='left', validate='1:1'))
assert df[['enet_todas', 'enet_NL', 'xgb_todas', 'xgb_NL']].notna().all().all(), "faltan predicciones de ML"
df['base'], df['fis'], df['hib'] = df['R_baseline'], df['R_fisica'], df['R_hibrido_anidado']
df['enet'], df['xgb'] = df[f'enet_{VERSION_ML}'], df[f'xgb_{VERSION_ML}']
y = df['R'].values


# 2. Métricas
def r2(yr, yp, ref=None):
    ref = yr.mean() if ref is None else ref
    return 1 - np.sum((yr - yp) ** 2) / np.sum((yr - ref) ** 2)


def fila_metricas(p):
    kN, kL = (df.f == 'n').values, (df.f == 'l').values
    return {'MAE': np.mean(np.abs(y - p)), 'RMSE': np.sqrt(np.mean((y - p) ** 2)), 'R2': r2(y, p),
            'MAE_N': np.mean(np.abs(y[kN] - p[kN])), 'R2_N': r2(y[kN], p[kN]),
            'MAE_L': np.mean(np.abs(y[kL] - p[kL])), 'R2_L': r2(y[kL], p[kL]),
            'sesgo_N': np.mean(p[kN] - y[kN]), 'sesgo_L': np.mean(p[kL] - y[kL])}


modelos_tabla = [
    ('Media por formación', 'base'),
    ('Modelo físico', 'fis'),
    ('ElasticNet (Napostá y Lolén)', 'enet_NL'),
    ('ElasticNet (cuatro formaciones)', 'enet_todas'),
    ('XGBoost (Napostá y Lolén)', 'xgb_NL'),
    ('XGBoost (cuatro formaciones)', 'xgb_todas'),
    ('Modelo híbrido', 'hib'),
]
tabla = pd.DataFrame([{'modelo': n, **fila_metricas(df[c].values)} for n, c in modelos_tabla])
tabla.to_csv('tabla_comparacion.csv', index=False, sep=';', decimal=',')
print("COMPARACIÓN (27 mediciones, 12 muestras; validación dejando una muestra afuera; escala R)")
print(tabla.round(2).to_string(index=False))

# varianza de R dentro de cada muestra y entre muestras
media_m = df.groupby('muestra')['R'].transform('mean')
sst = np.sum((y - y.mean()) ** 2)
frac_intra = np.sum((y - media_m) ** 2) / sst
media_f = df.groupby('f')['R'].transform('mean')
frac_form = np.sum((y - media_f) ** 2) / sst
print(f"\nVarianza de R dentro de las muestras: {100 * frac_intra:.0f} % | entre muestras: {100 * (1 - frac_intra):.0f} %")
print(f"Varianza de R dentro de cada formación: {100 * frac_form:.0f} % | entre formaciones: {100 * (1 - frac_form):.0f} %")


def num(v, nd=2):
    return f"{v:.{nd}f}".replace('.', ',').replace('-', '$-$')


with open('tabla_comparacion.tex', 'w', encoding='utf-8') as f:
    f.write("\\begin{table}[htbp]\n\t\\centering\n\t\\small\n\t\\setlength{\\tabcolsep}{4pt}\n"
            "\t\\caption{Desempeño de los modelos en la validación dejando una muestra afuera (27 mediciones de "
            "12 muestras de las formaciones Napostá y Lolén). Entre paréntesis se indican las formaciones "
            "usadas para entrenar los modelos de aprendizaje automático. El modelo físico utiliza los parámetros "
            "calibrados en laboratorio y la media por formación es la referencia. Las métricas se calculan sobre $R$; "
            "$R^2_N$ y $R^2_L$ se calculan respecto de la media de cada formación.}\n"
            "\t\\label{tab:comparacion_modelos}\n"
            "\t\\begin{tabular}{lccccccc}\n\t\t\\toprule\n"
            "\t\t & \\multicolumn{3}{c}{\\textbf{Total}} & \\multicolumn{2}{c}{\\textbf{Napostá}} & "
            "\\multicolumn{2}{c}{\\textbf{Lolén}} \\\\\n"
            "\t\t\\cmidrule(lr){2-4} \\cmidrule(lr){5-6} \\cmidrule(lr){7-8}\n"
            "\t\t\\textbf{Modelo} & \\textbf{MAE} & \\textbf{RMSE} & $\\boldsymbol{R^2}$ & \\textbf{MAE} & "
            "$\\boldsymbol{R^2_N}$ & \\textbf{MAE} & $\\boldsymbol{R^2_L}$ \\\\\n\t\t\\midrule\n")
    for _, r in tabla.iterrows():
        f.write(f"\t\t{r['modelo']} & {num(r['MAE'])} & {num(r['RMSE'])} & {num(r['R2'])} & "
                f"{num(r['MAE_N'])} & {num(r['R2_N'])} & {num(r['MAE_L'])} & {num(r['R2_L'])} \\\\\n")
    f.write("\t\t\\bottomrule\n\t\\end{tabular}\n\\end{table}\n")
print("Guardados: tabla_comparacion.csv, tabla_comparacion.tex")


def _estilo(ax):
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
    ax.grid(True, linestyle=':', alpha=0.6)


ORDEN = ['fis', 'enet', 'xgb', 'hib']

# 3. Paridad
fig, axs = plt.subplots(2, 2, figsize=(9, 8.6), sharex=True, sharey=True)
lim = (0, max(85, np.nanmax(df[ORDEN].values) + 3))
for ax, m in zip(axs.flat, ORDEN):
    _estilo(ax)
    ax.plot(lim, lim, color='black', ls='--', lw=1, zorder=1)
    for fm in ['n', 'l']:
        k = df.f == fm
        ax.scatter(df.loc[k, m], df.loc[k, 'R'], s=38, color=COL_FORM[fm], edgecolor='white', lw=0.8,
                   label=NOM_FORM[fm], zorder=3)
    mt = fila_metricas(df[m].values)
    ax.text(0.04, 0.96, f"MAE = {num(mt['MAE'])}\n$R^2$ = {num(mt['R2'])}", transform=ax.transAxes,
            va='top', fontsize=9.5, bbox=dict(boxstyle='round', fc='white', ec='0.7'))
    ax.set_title(NOM[m], loc='left', fontweight='bold')
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect('equal')
for ax in axs[1]:
    ax.set_xlabel('$R$ predicho')
for ax in axs[:, 0]:
    ax.set_ylabel('$R$ medido')
axs[0, 0].legend(loc='lower right', frameon=True)
fig.tight_layout()
fig.savefig('Comp1_paridad.png', dpi=300)
plt.close(fig)

# 4. Error absoluto medio por muestra
orden_m = (df.drop_duplicates('muestra').assign(o=lambda d: d.f.map({'n': 0, 'l': 1}))
           .sort_values(['o'], kind='stable').muestra.tolist())
err = {m: df.assign(ae=np.abs(df[m] - df['R'])).groupby('muestra')['ae'].mean().reindex(orden_m) for m in ORDEN}
fig, ax = plt.subplots(figsize=(11, 4.4))
_estilo(ax)
w = 0.2
xs = np.arange(len(orden_m))
for i, m in enumerate(ORDEN):
    ax.bar(xs + (i - 1.5) * w, err[m].values, width=w, color=COL[m], label=NOM[m], zorder=3)
ax.set_xticks(xs)
ax.set_xticklabels([f"{s}\n({NOM_FORM[df.loc[df.muestra == s, 'f'].iloc[0]]})" for s in orden_m], fontsize=8.5)
ax.set_ylabel('Error absoluto medio en $R$')
ax.axvline(5.5, color='0.4', lw=1)
ax.set_xlim(-0.6, len(orden_m) - 0.4)
ax.legend(ncol=4, loc='lower center', bbox_to_anchor=(0.5, 1.0), frameon=False)
fig.tight_layout()
fig.savefig('Comp2_error_por_muestra.png', dpi=300)
plt.close(fig)

# 5. Respuesta angular por muestra
grilla = np.arange(0.0, 90.5, 1.0)

# modelo físico: parámetros de laboratorio
fis0 = hib.FisicaPlastica(hib.E_GPA, cal_n, cal_l)
for c in fis0.capas_ml():
    torch.nn.init.zeros_(c.weight)
    torch.nn.init.zeros_(c.bias)

# configuración elegida en cada muestra
cfgs = [c for c in h.columns if c.startswith('R_λM=')]
cfg_muestra = {}
for s, g in h.groupby('muestra'):
    dif = {c: np.abs(g[c] - g['R_hibrido_anidado']).max() for c in cfgs}
    cfg_muestra[s] = min(dif, key=dif.get)[2:]

curvas_h, curvas_f, control = {}, {}, []
for s in orden_m:
    te = (datos['muestra'] == s).values
    tr_d, te_d = datos[~te].reset_index(drop=True), datos[te].reset_index(drop=True)
    modelo = hib.entrenar(cal_n, cal_l, hib.tensores(tr_d, tr_d), **hib.GRID[cfg_muestra[s]])
    rep = pd.concat([te_d.iloc[[0]]] * len(grilla), ignore_index=True)
    rep['alfa'] = grilla
    with torch.no_grad():
        d = hib.tensores(tr_d, rep)
        curvas_h[s] = hib.a_R(hib.correr(modelo, d), d['A']).numpy()
        curvas_f[s] = hib.a_R(hib.correr(fis0, d), d['A']).numpy()
        dt = hib.tensores(tr_d, te_d)
        control.append(np.abs(hib.a_R(hib.correr(modelo, dt), dt['A']).numpy()
                              - df.set_index(clave).loc[list(zip(te_d.muestra, te_d.alfa, te_d.R)), 'hib'].values).max())
print(f"Control: diferencia máxima entre las curvas del híbrido y sus predicciones guardadas = {max(control):.3f}")

ce = pd.read_csv('curvas_enet_loso.csv', sep=';', decimal=',')
cx = pd.read_csv('curvas_xgb_loso.csv', sep=';', decimal=',')
ce, cx = ce[ce.entrenamiento == VERSION_ML], cx[cx.entrenamiento == VERSION_ML]

fig, axs = plt.subplots(4, 3, figsize=(12, 13), sharex=True)
for ax, s in zip(axs.flat, orden_m):
    _estilo(ax)
    filas = df[df.muestra == s]
    fm = filas.f.iloc[0]
    ax.plot(grilla, curvas_f[s], color=COL['fis'], lw=1.8, ls='--', zorder=2)
    g = ce[ce.muestra == s].sort_values('alfa')
    ax.step(np.r_[g.alfa.values - 5, 90], np.r_[g.R_pred.values, g.R_pred.values[-1]], where='post',
            color=COL['enet'], lw=1.6, zorder=2)
    g = cx[cx.muestra == s].sort_values('alfa')
    ax.plot(g.alfa, g.R_pred, color=COL['xgb'], lw=1.6, zorder=2)
    ax.plot(grilla, curvas_h[s], color=COL['hib'], lw=2.2, zorder=3)
    ax.scatter(filas.alfa, filas.R, s=55, color='black', edgecolor='white', lw=1.2, zorder=5)
    th = filas.theta.iloc[0]
    fila_d = datos[datos.muestra == s].iloc[0]
    if pd.isna(fila_d['S_S2[mm]']):
        extra = ", sin foliaciones medidas"
    elif pd.isna(th):
        extra = r", sin $\theta$: $S_1$ inactiva"
    else:
        extra = rf", $\theta$ = {th:.0f}°"
    ax.set_title(f"{s} ({NOM_FORM[fm]}{extra})", loc='left', fontsize=10, fontweight='bold')
    ax.set_xlim(-2, 92); ax.set_xticks([0, 30, 60, 90]); ax.set_ylim(0, 85)
for ax in axs[-1]:
    ax.set_xlabel(r'$\alpha$ [°]')
for ax in axs[:, 0]:
    ax.set_ylabel('$R$')
hs = [Line2D([], [], marker='o', ls='', color='black', mec='white', ms=8, label='$R$ medido'),
      Line2D([], [], color=COL['fis'], lw=1.8, ls='--', label=NOM['fis']),
      Line2D([], [], color=COL['enet'], lw=1.6, label=NOM['enet']),
      Line2D([], [], color=COL['xgb'], lw=1.6, label=NOM['xgb']),
      Line2D([], [], color=COL['hib'], lw=2.2, label=NOM['hib'])]
fig.legend(handles=hs, loc='lower center', ncol=5, frameon=False)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig('Comp3_respuesta_angular.png', dpi=300)
plt.close(fig)


figuras_alfa_ucs()
