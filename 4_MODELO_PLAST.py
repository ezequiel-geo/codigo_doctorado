import numpy as np
import scipy.optimize
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import json
import os
import csv
import concurrent.futures
import pandas as pd
import seaborn as sns

# 0. CONFIGURACIÓN
# Convención: compresión positiva.
#   alfa = ángulo entre la dirección de carga y el plano de S2
#   beta = ángulo entre la dirección de carga y el plano de S1
#   theta = 90 - ángulo = ángulo entre la normal al plano y el eje de carga
# El rebote R se usa solo en los gráficos de comparación (UCS estimada a partir de R).
# psi se define como ángulo de dilatancia [°]; en el modelo entra tan(psi).

# Orden de cada vector de límites:
#   matriz: c1 [MPa], c2 [MPa], mu
#   S2, S1: c1 [MPa], c2 [MPa], mu, psi [°]
FORMACIONES = {
    'N': {
        'nombre': 'Napostá', 'E_gpa': 9.5, 'nu': 0.25,
        'ensayos': ['DI_NARDO_N1_limpio.txt', 'DI_NARDO_N2_limpio.txt'],
        # Di Nardo (1988): carga normal a S0. Ángulos estimados con las
        # actitudes de campo (mediana S0-S2 = 31°, S0-S1 = 27°)
        'alfa_lab': 59.0, 'beta_lab': 63.0,
        'delta': 25.0,                 # ángulo S2-S1 (mediana de campo)
        'limites': [(10.0, 55.0), (100.0, 25000.0), (0.80, 1.50),
                    (0.1, 55.0), (100.0, 25000.0), (0.15, 0.35), (0.0, 12.0),
                    (7.0, 20.0), (100.0, 25000.0), (0.25, 0.70), (0.0, 12.0)],
        # Correlación R-UCS
        'ucs_ctrl': [142.5, 117.2], 'r_ctrl': [57, 52], 'exp_b': 0.25,
        # Ensayos propios a orientación conocida (validación)
        'lab_validacion': [{'id': 'M1E', 'alfa': 54.0, 'ucs': [147, 177, 106, 140]},
                           {'id': 'M2E', 'alfa': 31.0, 'ucs': [105, 129, 118]}],
        'col_ml': 'R_pred_Naposta',
        'color_campo': '#6b9ac4',
    },
    'P': {
        'nombre': 'Providencia', 'E_gpa': 7.8, 'nu': 0.25,
        'ensayos': ['DI_NARDO_P1_limpio.txt', 'DI_NARDO_P2_limpio.txt'],
        # Carga normal a S0 (mediana S0-S2 = 19°). S1 sin actitudes de campo:
        # beta se estima con delta = 25°
        'alfa_lab': 71.0, 'beta_lab': 96.0,
        'delta': 25.0,
        'limites': [(10.0, 55.0), (100.0, 25000.0), (0.80, 1.50),
                    (6.0, 55.0), (100.0, 25000.0), (0.15, 0.35), (0.0, 12.0),
                    (7.0, 20.0), (100.0, 25000.0), (0.25, 0.70), (0.0, 12.0)],
        'ucs_ctrl': None, 'r_ctrl': None, 'exp_b': 0.25,
        'lab_validacion': [],
        'col_ml': None,
    },
    'L': {
        'nombre': 'Lolén', 'E_gpa': 'por_probeta', 'nu': 0.30,
        'ensayos': ['DI_NARDO_L1_limpio.txt', 'DI_NARDO_L2_limpio.txt'],
        # Di Nardo (1988): carga normal a S2 -> alfa = 90; S2-S1 = 28° (campo)
        'alfa_lab': 90.0, 'beta_lab': 62.0,
        'delta': 28.0,
        'limites': [(5.0, 16.0), (100.0, 15000.0), (0.80, 1.50),
                    (6.0, 16.0), (100.0, 7500.0), (0.10, 0.35), (0.0, 12.0),
                    (4.5, 9.0), (100.0, 9000.0), (0.25, 0.75), (0.0, 12.0)],
        'ucs_ctrl': [47.5], 'r_ctrl': [50], 'exp_b': 0.25,
        'lab_validacion': [],
        'col_ml': 'R_pred_Lolen',
        'color_campo': '#7fb382',
    },
}

FORMACIONES_A_CORRER = ['N', 'P', 'L']
ARCHIVO_CAMPO = 'DF_CAMPO.txt'
ARCHIVO_PARAMS = 'calibracion_final.json'
CALIBRAR_DE_CERO = False    # False: usa los parámetros de ARCHIVO_PARAMS
TRUNCAR_EN_PICO = True      # calibración hasta el pico de cada ensayo
DEF_UCS = 'pico'            # 'pico' = deformación media de pico de los ensayos; o un número
FRAC_E = 0.5                # E por probeta: recta por el origen hasta FRAC_E * tensión de pico
EJECUTAR_BOOTSTRAP = False
N_BOOTSTRAP = 100           # número de réplicas
LARGO_BLOQUE = 3            # largo de bloque del bootstrap residual
SEMILLA = 1

MOSTRAR_GEOMETRIA_CAMPO = False   # True: agrega el modelo evaluado con alfa y beta medidos en cada estación

ETIQUETAS = ['c1_M', 'c2_M', 'mu_M',
             'c1_S2', 'c2_S2', 'mu_S2', 'psi_S2',
             'c1_S1', 'c2_S1', 'mu_S1', 'psi_S1']


# 1. MODELO CONSTITUTIVO (adaptación axial de Leroy y Sassi)
def vector_a_params(p):
    return ({'c1': p[0], 'c2': p[1], 'mu': p[2]},
            {'c1': p[3], 'c2': p[4], 'mu': p[5], 'psi': p[6]},
            {'c1': p[7], 'c2': p[8], 'mu': p[9], 'psi': p[10]})


def params_a_vector(params):
    return ([params['matriz'][k] for k in ['c1', 'c2', 'mu']]
            + [params['s2'][k] for k in ['c1', 'c2', 'mu', 'psi']]
            + [params['s1'][k] for k in ['c1', 'c2', 'mu', 'psi']])


class SimuladorLeroySassi:
    def __init__(self, E_gpa, nu):
        self.E = E_gpa * 1e9
        self.nu = nu

    # Matriz: banda de corte en el ángulo de Coulomb
    def qc_matriz(self, pc, pm):
        phi = np.arctan(pm['mu'])
        return 2 * (pm['c1'] * 1e6 * np.cos(phi) + pc * np.sin(phi)) / (1 - np.sin(phi))

    def def_matriz(self, q, pc, pm):
        # gamma = (q - qc)(1 - sin phi)/(2 c2 cos phi); proyección axial
        # sin(th_c)cos(th_c) = cos(phi)/2  ->  eps = (q - qc)(1 - sin phi)/(4 c2)
        phi = np.arctan(pm['mu'])
        qc = self.qc_matriz(pc, pm)
        return np.where(q > qc, (q - qc) * (1 - np.sin(phi)) / (4 * pm['c2'] * 1e6), 0.0)

    # Foliaciones: plano de debilidad (Jaeger)
    @staticmethod
    def _geom(ang_deg):
        th = np.deg2rad(90.0 - ang_deg)
        return abs(np.sin(th)), np.cos(th)

    def qc_fol(self, pc, pf, ang_deg):
        s, c = self._geom(ang_deg)
        den = s * c - pf['mu'] * c**2
        if den <= 1e-6:
            return np.inf                           # el plano no desliza en compresión
        return (pf['c1'] * 1e6 + pf['mu'] * pc) / den

    def def_fol(self, q, pc, pf, ang_deg):
        # gamma = (tau - mu*sigma_n - c1)/c2 = (q - qc)(s c - mu c^2)/c2
        # eps_22 (acortamiento) = gamma (s c - tan(psi) c^2)
        s, c = self._geom(ang_deg)
        qc = self.qc_fol(pc, pf, ang_deg)
        if not np.isfinite(qc):
            return np.zeros_like(q)
        gamma = np.where(q > qc, (q - qc) * (s * c - pf['mu'] * c**2) / (pf['c2'] * 1e6), 0.0)
        return gamma * max(s * c - np.tan(np.deg2rad(pf['psi'])) * c**2, 0.0)

    def simular(self, pc_pa, q_tray, pm, ps2, ps1, a_s2, a_s1):
        q = np.abs(np.asarray(q_tray, dtype=float))
        ee = (q + pc_pa * (1 - 2 * self.nu)) / self.E
        return (ee + self.def_matriz(q, pc_pa, pm)
                + self.def_fol(q, pc_pa, ps2, a_s2)
                + self.def_fol(q, pc_pa, ps1, a_s1))

    def ucs(self, pm, ps2, ps1, a_s2, a_s1, eps, pc=0.0, q_max=600e6):
        q = np.linspace(0, q_max, 6000)
        d = self.simular(pc, q, pm, ps2, ps1, a_s2, a_s1)
        return np.interp(eps, d, q) / 1e6 if d[-1] >= eps else np.nan


def violacion_restricciones(p):
    # Las foliaciones son planos de debilidad: su cohesión y su fricción no
    # pueden superar las de la matriz (Jaeger, 1960).
    return (max(p[3] - p[0], 0) + max(p[7] - p[0], 0)
            + max(p[5] - p[2], 0) + max(p[9] - p[2], 0))


def objetivo(p, lista_datos, nu):
    v = violacion_restricciones(p)
    if v > 0:
        return 1.0 + v                      # penalización
    pm, ps2, ps1 = vector_a_params(p)
    err = 0.0
    for d in lista_datos:
        sd = SimuladorLeroySassi(d['E'], nu).simular(d['pc'] * 1e6, d['e_r'] * 1e6, pm, ps2, ps1, d['alfa'], d['beta'])
        r = np.sqrt(np.mean((sd - d['d_r'])**2))
        err += r if np.isfinite(r) else 1e15
    return err


def remuestreo_bloques(res, largo, rng):
    # Bootstrap por bloques móviles
    n = len(res)
    if largo <= 1:
        return rng.choice(res, n, replace=True)
    inicios = rng.integers(0, n - largo + 1, size=int(np.ceil(n / largo)))
    return np.concatenate([res[i:i + largo] for i in inicios])[:n]


def worker_bootstrap(args):
    i, lista_datos, nu, p_calib, limites, semilla = args
    rng = np.random.default_rng(semilla)
    pm, ps2, ps1 = vector_a_params(p_calib)
    sinteticos = []
    for d in lista_datos:
        base = SimuladorLeroySassi(d['E'], nu).simular(d['pc'] * 1e6, d['e_r'] * 1e6, pm, ps2, ps1,
                                                        d['alfa'], d['beta'])
        res = d['d_r'] - base
        res = res[1:]                       # el punto (0, 0) no tiene residuo
        sint = base.copy()
        sint[1:] += remuestreo_bloques(res, LARGO_BLOQUE, rng)
        sinteticos.append({**d, 'd_r': sint})
    rb = scipy.optimize.differential_evolution(objetivo, limites, args=(sinteticos, nu),
                                               popsize=15, tol=1e-3, maxiter=3000, polish=True,
                                               x0=np.asarray(p_calib),
                                               seed=int(rng.integers(1e9)))
    return rb.x


# 2. UTILIDADES
def cargar_ensayos(cfg):
    datos, eps_pico = [], []
    colores = ['red', 'blue', 'green', 'orange']
    for i, arch in enumerate(cfg['ensayos']):
        raw = np.loadtxt(arch, skiprows=1, delimiter=",")
        i_pico = int(np.argmax(raw[:, 1]))
        eps_pico.append(raw[i_pico, 0])
        if cfg['E_gpa'] == 'por_probeta':
            m = (raw[:, 1] > 0) & (raw[:, 1] <= FRAC_E * raw[i_pico, 1])
            E = float(np.sum(raw[m, 0] * raw[m, 1]) / np.sum(raw[m, 0]**2) / 1e3)   # GPa
        else:
            E = float(cfg['E_gpa'])
        datos.append({'d_r': raw[:, 0], 'e_r': raw[:, 1], 'alfa': cfg['alfa_lab'], 'E': E,
                      'beta': cfg['beta_lab'], 'pc': 0.0, 'color': colores[i % 4],
                      'archivo': arch, 'i_pico': i_pico})
    calib = [{**d, 'd_r': d['d_r'][:d['i_pico'] + 1], 'e_r': d['e_r'][:d['i_pico'] + 1]}
             if TRUNCAR_EN_PICO else d for d in datos]
    return datos, calib, float(np.mean(eps_pico))


def cargar_campo_geometria(formacion):
    # Mediciones de campo con alfa y beta medidos
    df = pd.read_csv(ARCHIVO_CAMPO)
    df.columns = [c.strip() for c in df.columns]
    df['formacion'] = df['formacion'].astype(str).str.strip().str.upper()
    return df[(df['formacion'] == formacion.upper()) & df['beta'].notna()][['ensayo', 'alfa', 'beta', 'R']].copy()


def cargar_campo(formacion):
    alfa, r = [], []
    with open(ARCHIVO_CAMPO, 'r', encoding='utf-8') as f:
        for fila in csv.DictReader(f):
            if fila['formacion'].strip().upper() == formacion.upper():
                alfa.append(float(fila['alfa']))
                r.append(float(fila['R']))
    return np.array(alfa), np.array(r)


def fmt(x, nd=2):
    return f"{x:,.{nd}f}".replace(",", "X").replace(".", ",").replace("X", ".")


ETIQ_BINS = [f"{i}-{i+10}" for i in range(0, 90, 10)]


def boxplot_campo(ax, formacion, coef_a, exp_b, color):
    alfa_c, r_c = cargar_campo(formacion)
    df = pd.DataFrame({'alfa': alfa_c, 'ucs': coef_a * r_c**exp_b})
    df['bin_alfa'] = pd.cut(df['alfa'], bins=np.arange(0, 91, 10), labels=ETIQ_BINS, include_lowest=True)
    sns.boxplot(data=df, x='bin_alfa', y='ucs', color=color, width=0.35, linewidth=1.2,
                fliersize=4, flierprops={'marker': 'o', 'markerfacecolor': 'gray', 'alpha': 0.5},
                medianprops={'color': 'black', 'linewidth': 1.5}, ax=ax, zorder=1)
    n = df['bin_alfa'].value_counts().reindex(ETIQ_BINS).fillna(0).astype(int)
    ax.set_xticks(range(9))
    ax.set_xticklabels([f"{b}\n(n={k})" for b, k in zip(ETIQ_BINS, n)])


def eje_r(ax, coef_a, exp_b):
    axr = ax.secondary_yaxis('right', functions=(lambda u: (np.clip(u, 1e-9, None) / coef_a)**(1 / exp_b),
                                                 lambda r: coef_a * np.clip(r, 0, None)**exp_b))
    axr.set_ylabel("Rebote ($R$)", fontsize=11, fontweight='bold')


def puntos_validacion(ax, cfg, x_de_alfa):
    for v in cfg['lab_validacion']:
        u = np.array(v['ucs'], dtype=float)
        ax.errorbar(x_de_alfa(v['alfa']), u.mean(), yerr=[[u.mean() - u.min()], [u.max() - u.mean()]],
                    fmt='D', color='darkorange', mec='black', capsize=4, zorder=12)
        ax.annotate(v['id'], (x_de_alfa(v['alfa']), u.mean()), xytext=(6, 4), textcoords='offset points')


# 3. CALIBRACIÓN Y GRÁFICOS POR FORMACIÓN
def procesar(clave, cfg, params_previos):
    print(f"\n========== {cfg['nombre']} ({clave}) ==========")
    datos, datos_calib, eps_pico = cargar_ensayos(cfg)
    E_repr = float(np.mean([d['E'] for d in datos]))      # E medio de las probetas
    simu = SimuladorLeroySassi(E_repr, cfg['nu'])
    print("    E [GPa]: " + ", ".join(f"{d['archivo'].split('_')[2]}={d['E']:.2f}" for d in datos)
          + f" | E representativo = {E_repr:.2f}")
    eps_ucs = eps_pico if DEF_UCS == 'pico' else float(DEF_UCS)
    lim = cfg['limites']

    if CALIBRAR_DE_CERO or clave not in params_previos:
        res = scipy.optimize.differential_evolution(
            objetivo, lim, args=(datos_calib, cfg['nu']),
            popsize=15, seed=SEMILLA, tol=1e-8, maxiter=3000, workers=-1, updating='deferred')
        p, rmse = list(res.x), float(res.fun)
    else:
        p = params_a_vector(params_previos[clave])
        rmse = objetivo(p, datos_calib, cfg['nu'])
    pm, ps2, ps1 = vector_a_params(p)

    en_limite = []
    for k, v, (lo, hi) in zip(ETIQUETAS, p, lim):
        borde = min(v - lo, hi - v) < 0.01 * (hi - lo)
        en_limite.append(bool(borde))
        print(f"    {k:7s} = {v:10.3f}{'  <-- en el límite' if borde else ''}")
    qc = {'M': simu.qc_matriz(0, pm) / 1e6, 'S2': simu.qc_fol(0, ps2, cfg['alfa_lab']) / 1e6,
          'S1': simu.qc_fol(0, ps1, cfg['beta_lab']) / 1e6}
    q_max_lab = max(d['e_r'].max() for d in datos)
    activos = [k for k, v in qc.items() if v < q_max_lab]
    print(f"    RMSE = {rmse:.3e} | q_c en el ensayo [MPa]: "
          + ", ".join(f"{k}={v:.1f}" for k, v in qc.items())
          + f" | activos en el ensayo: {', '.join(activos) or 'ninguno'}")

    resultado = {'matriz': dict(zip(['c1', 'c2', 'mu'], p[0:3])),
                 's2': dict(zip(['c1', 'c2', 'mu', 'psi'], p[3:7])),
                 's1': dict(zip(['c1', 'c2', 'mu', 'psi'], p[7:11])),
                 'rmse': float(rmse), 'E_gpa': [d['E'] for d in datos], 'E_repr': E_repr, 'nu': cfg['nu'],
                 'alfa_lab': cfg['alfa_lab'], 'beta_lab': cfg['beta_lab'],
                 'eps_ucs': eps_ucs, 'en_limite': dict(zip(ETIQUETAS, en_limite)),
                 'activos_en_ensayo': activos}

    # Ajuste de las curvas de laboratorio
    plt.figure(figsize=(8, 6))
    for i, d in enumerate(datos):
        q = np.linspace(0, d['e_r'][:d['i_pico'] + 1].max(), 300) * 1e6
        plt.plot(d['d_r'], d['e_r'], 'o', color=d['color'], alpha=0.5, label=f'Laboratorio {i+1}')
        plt.plot(SimuladorLeroySassi(d['E'], cfg['nu']).simular(0, q, pm, ps2, ps1, d['alfa'], d['beta']), q / 1e6, '-',
                 color=d['color'], lw=2, label=f'Modelo {i+1}')
    texto = (rf"$c_{{1,M}}$: {p[0]:.1f} MPa | $\mu_M$: {p[2]:.2f}" + "\n"
             rf"$c_{{1,S_2}}$: {p[3]:.1f} MPa | $\mu_{{S_2}}$: {p[5]:.2f} | $\psi_{{S_2}}$: {p[6]:.1f}°" + "\n"
             rf"$c_{{1,S_1}}$: {p[7]:.1f} MPa | $\mu_{{S_1}}$: {p[9]:.2f} | $\psi_{{S_1}}$: {p[10]:.1f}°")
    plt.annotate(texto, xy=(0.05, 0.80), xycoords='axes fraction', fontsize=9,
                 bbox=dict(boxstyle="round", fc="white", ec="gray", alpha=0.8))
    plt.xlabel("Deformación axial"); plt.ylabel("Tensión desviadora $q$ [MPa]")
    plt.legend(loc='lower right'); plt.tight_layout(); plt.savefig(f'1_Ajuste_Curva_{clave}.png', dpi=300)
    plt.close()

    # Bootstrap
    df_b = None
    arch_rep = f'bootstrap_replicas_{clave}.csv'
    if not EJECUTAR_BOOTSTRAP and not CALIBRAR_DE_CERO and os.path.exists(arch_rep):
        df_b = pd.read_csv(arch_rep)
    if EJECUTAR_BOOTSTRAP:
        print(f"    Bootstrap ({N_BOOTSTRAP} muestras)...")
        tareas = [(i, datos_calib, cfg['nu'], p, lim, SEMILLA * 100000 + i)
                  for i in range(N_BOOTSTRAP)]
        with concurrent.futures.ProcessPoolExecutor() as ex:
            boots = list(ex.map(worker_bootstrap, tareas))
        df_b = pd.DataFrame(boots, columns=ETIQUETAS)
        df_b.to_csv(arch_rep, index=False)
    if df_b is not None:
        rep = df_b.agg(['mean', 'std', 'median',
                        lambda x: x.quantile(0.025), lambda x: x.quantile(0.975)]).T
        rep.columns = ['Media', 'Desv_Est', 'Mediana', 'IC_2.5', 'IC_97.5']
        rep['Frac_en_limite'] = [float(np.mean(np.minimum(df_b[c] - lo, hi - df_b[c]) < 0.01 * (hi - lo)))
                                 for c, (lo, hi) in zip(ETIQUETAS, lim)]
        rep.to_csv(f'reporte_bootstrap_{clave}.csv')
        resultado['bootstrap'] = rep.to_dict(orient='index')
        resultado['B'] = int(len(df_b))
        fig_b, axes = plt.subplots(4, 3, figsize=(15, 12))
        for idx, ax in enumerate(axes.flatten()[:11]):
            ax.hist(df_b.iloc[:, idx], color='teal', edgecolor='white', bins=15)
            ax.axvline(lim[idx][0], color='k', ls=':'); ax.axvline(lim[idx][1], color='k', ls=':')
            ax.set_title(ETIQUETAS[idx])
        axes.flatten()[11].axis('off')
        plt.tight_layout(); plt.savefig(f'Bootstrap_{clave}.png'); plt.close()

    # UCS vs alfa
    delta = cfg['delta']
    alphas = np.linspace(0, 90, 91)
    ucs_values = np.array([simu.ucs(pm, ps2, ps1, a, a + delta, eps_ucs) for a in alphas])
    resultado['ucs_alfa'] = {int(a): (None if np.isnan(u) else round(float(u), 1)) for a, u in zip(alphas[::10], ucs_values[::10])}
    banda = None
    if df_b is not None:                          # IC del 95 %
        curvas = []
        for _, fila in df_b.iterrows():
            bm, b2, b1 = vector_a_params(fila[ETIQUETAS].to_numpy())
            curvas.append([simu.ucs(bm, b2, b1, a, a + delta, eps_ucs) for a in alphas])
        curvas = np.array(curvas)
        banda = (np.nanpercentile(curvas, 2.5, axis=0), np.nanpercentile(curvas, 97.5, axis=0))
        resultado['ucs_alfa_IC95'] = {int(a): [round(float(lo), 1), round(float(hi), 1)]
                                      for a, lo, hi in zip(alphas[::10], banda[0][::10], banda[1][::10])}
    plt.figure(figsize=(8, 6))
    if banda is not None:
        plt.fill_between(alphas, banda[0], banda[1], color='b', alpha=0.15, label='IC 95 % (bootstrap)')
    plt.plot(alphas, ucs_values, 'b-', lw=2.5, label=f'Modelo (UCS a $\\varepsilon$ = {eps_ucs*100:.2f}%)')
    puntos_validacion(plt.gca(), cfg, lambda a: a)
    plt.xlabel(r"$\alpha$ [°]"); plt.ylabel("UCS [MPa]")
    plt.grid(True, linestyle=':', alpha=0.6); plt.legend(); plt.tight_layout()
    plt.savefig(f'2_Alfa_vs_UCS_{clave}.png', dpi=300); plt.close()

    # Curvas por orientación
    q_sim = np.linspace(0, 250e6, 1000); alphas_plot = np.arange(0, 91, 10); cmap = plt.get_cmap('jet')
    plt.figure(figsize=(10, 8))
    for i, a in enumerate(alphas_plot):
        plt.plot(simu.simular(0, q_sim, pm, ps2, ps1, a, a + delta), q_sim / 1e6, lw=2,
                 color=cmap(i / len(alphas_plot)), label=rf'$\alpha={int(a)}^\circ$')
    plt.xlabel('Deformación axial'); plt.ylabel('Tensión desviadora $q$ [MPa]')
    plt.xlim(0, 2 * eps_ucs); plt.ylim(0, 1.5 * np.nanmax(ucs_values))
    plt.legend(title="Orientación", bbox_to_anchor=(1.02, 1), loc='upper left')
    plt.tight_layout(); plt.savefig(f'3_Curvas_Ten_Def_Final_{clave}.png', dpi=300); plt.close()

    # Deformación plástica de S2
    plt.figure(figsize=(10, 8))
    for i, a in enumerate(alphas_plot):
        plt.plot(simu.def_fol(q_sim, 0, ps2, a), q_sim / 1e6, lw=2,
                 color=cmap(i / len(alphas_plot)), label=rf'$\alpha={int(a)}^\circ$')
    plt.xlabel('Deformación plástica $S_2$'); plt.ylabel('Tensión desviadora $q$ [MPa]')
    plt.ylim(0, 1.5 * np.nanmax(ucs_values)); plt.legend(loc='upper right')
    plt.tight_layout(); plt.savefig(f'4_Solo_S2_{clave}.png', dpi=300); plt.close()

    # Tensión de fluencia vs alfa
    ag = np.linspace(0, 90, 181)
    plt.figure(figsize=(8, 6))
    plt.plot(ag, [simu.qc_matriz(0, pm) / 1e6] * len(ag), 'b-', lw=2.5, label='Matriz')
    plt.plot(ag, [simu.qc_fol(0, ps2, a) / 1e6 for a in ag], 'r-', lw=2.5, label='$S_2$')
    plt.plot(ag, [simu.qc_fol(0, ps1, a + delta) / 1e6 for a in ag], 'g-', lw=2.5, label='$S_1$')
    plt.xlabel(r"$\alpha$ [°]"); plt.ylabel("Tensión de fluencia [MPa]")
    plt.grid(True, linestyle=':', alpha=0.6); plt.ylim(0, 1.5 * qc['M']); plt.legend()
    plt.tight_layout(); plt.savefig(f'5_Alfa_vs_QC_{clave}.png', dpi=300); plt.close()

    # Comparación con los datos de campo
    if cfg['ucs_ctrl'] is not None:
        coef_a = float(np.mean(np.array(cfg['ucs_ctrl']) / np.array(cfg['r_ctrl'], float)**cfg['exp_b']))
        exp_b = cfg['exp_b']
        resultado['correlacion_R'] = {'a': coef_a, 'b': exp_b}
        x_cat = lambda a: (np.asarray(a) - 5) / 10.0

        fig, ax = plt.subplots(figsize=(10, 6))
        try:
            boxplot_campo(ax, clave, coef_a, exp_b, cfg.get('color_campo', '#6b9ac4'))
        except Exception as e:
            print(f"    Error campo: {e}")
        if banda is not None:
            ax.fill_between(x_cat(alphas), banda[0], banda[1], color='#2c3e50', alpha=0.15, zorder=5)
        ax.plot(x_cat(alphas), ucs_values, color='#2c3e50', lw=2.5, zorder=10)
        puntos_validacion(ax, cfg, x_cat)
        # Modelo en la geometría (alfa, beta) de cada medición de campo
        geo = cargar_campo_geometria(clave) if MOSTRAR_GEOMETRIA_CAMPO else pd.DataFrame()
        hay_geo = len(geo) > 0
        if hay_geo:
            geo['ucs_modelo'] = [simu.ucs(pm, ps2, ps1, a, b, eps_ucs) for a, b in zip(geo['alfa'], geo['beta'])]
            geo['ucs_campo'] = coef_a * geo['R']**exp_b
            geo.to_csv(f'campo_vs_modelo_{clave}.csv', index=False)
            rho = geo[['R', 'ucs_modelo']].corr(method='spearman').iloc[0, 1]
            resultado['campo_geometria'] = {'n': int(len(geo)), 'spearman_R_vs_modelo': float(rho)}
            print(f"    Campo con alfa y beta medidos: n = {len(geo)}, Spearman(R, UCS modelo) = {rho:.2f}")
            xj = np.minimum(geo['alfa'] // 10, 8) + np.random.default_rng(0).uniform(-0.15, 0.15, len(geo))
            ax.plot(xj, geo['ucs_modelo'], 'x', color='firebrick', ms=6, mew=1.5, zorder=11)
        ax.set_xlim(-0.5, 8.5)
        ax.set_xlabel(r"Orientación de la carga $\alpha$ [°]", fontsize=11, fontweight='bold')
        ax.set_ylabel("Resistencia a la compresión uniaxial (UCS) [MPa]", fontsize=11, fontweight='bold')
        ax.grid(True, axis='y', linestyle='--', alpha=0.7)
        eje_r(ax, coef_a, exp_b)
        h = [Line2D([0], [0], color='#2c3e50', lw=2.5),
             mpatches.Patch(facecolor=cfg.get('color_campo', '#6b9ac4'), edgecolor='black', linewidth=1.2)]
        l = ['Modelo de plasticidad', 'Datos de campo (R)']
        if cfg['lab_validacion']:
            h.append(Line2D([0], [0], marker='D', color='darkorange', mec='black', ls='none'))
            l.append('Laboratorio (validación)')
        if hay_geo:
            h.append(Line2D([0], [0], marker='x', color='firebrick', mew=1.5, ls='none'))
            l.append(r'Modelo en ($\alpha$, $\beta$) medidos')
        if banda is not None:
            h.append(mpatches.Patch(facecolor='#2c3e50', alpha=0.15))
            l.append('IC 95 % del modelo')
        ax.legend(h, l, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=True, edgecolor='black')
        plt.tight_layout(); plt.savefig(f'Alfa_vs_UCS_y_R_Campo_{clave}.png', dpi=300); plt.close()

        if cfg['col_ml']:
            for variante in ['continuo', 'xgb_binned', 'binned']:
                fig, ax = plt.subplots(figsize=(10, 6))
                try:
                    boxplot_campo(ax, clave, coef_a, exp_b, cfg.get('color_campo', '#85a3c2'))
                except Exception as e:
                    print(f"    Error campo: {e}")
                if variante == 'binned':
                    ax.plot(np.arange(9), [np.nanmean(ucs_values[i*10:(i+1)*10]) for i in range(9)],
                            color='#2c3e50', lw=2, marker='o', markersize=5, zorder=10)
                else:
                    ax.plot(x_cat(alphas), ucs_values, color='#2c3e50', lw=2.5, zorder=10)
                try:
                    col = cfg['col_ml']
                    df_x = pd.read_csv('predicciones_xgb_completas.csv', sep=';', decimal=',')
                    if variante == 'continuo':
                        ax.plot(df_x['alfa'] / 10.0, coef_a * df_x[col]**exp_b, color='firebrick', lw=2, zorder=9)
                    else:
                        df_x['bin_index'] = (df_x['alfa'] // 10).clip(upper=8)
                        xg = df_x.groupby('bin_index')[col].mean().reset_index()
                        ax.plot(xg['bin_index'], coef_a * xg[col]**exp_b, color='firebrick',
                                lw=2, marker='o', markersize=5, zorder=9)
                    df_e = pd.read_csv('predicciones_enet_completas.csv', sep=';', decimal=',')
                    ax.plot(x_cat(df_e['alfa_center']), coef_a * df_e[col]**exp_b, color='forestgreen',
                            lw=2, marker='s', markersize=5, linestyle='--', zorder=9)
                except Exception as e:
                    if variante == 'continuo':
                        print(f"    Sin CSV de ML: {e}")
                ax.set_xlim(-0.5, 8.5)
                ax.set_xlabel(r"Orientación de la carga $\alpha$ [°]", fontsize=11, fontweight='bold')
                ax.set_ylabel("Resistencia a la compresión uniaxial (UCS) [MPa]", fontsize=11, fontweight='bold')
                ax.grid(True, axis='y', linestyle='--', alpha=0.7)
                eje_r(ax, coef_a, exp_b)
                ax.legend([Line2D([0], [0], color='#2c3e50', lw=2.5, marker='o' if variante == 'binned' else None),
                           Line2D([0], [0], color='firebrick', lw=2, marker=None if variante == 'continuo' else 'o'),
                           Line2D([0], [0], color='forestgreen', lw=2, marker='s', linestyle='--'),
                           mpatches.Patch(facecolor=cfg.get('color_campo', '#85a3c2'), edgecolor='black', linewidth=1.2)],
                          ['Modelo de plasticidad (físico)', 'XGBoost (data-driven)',
                           'ElasticNet (data-driven)', 'Datos de campo (R)'],
                          loc='lower left', frameon=True, edgecolor='black', fontsize=9)
                plt.tight_layout(); plt.savefig(f'Comparacion_Modelos_{variante}_{clave}.png', dpi=300)
                plt.close()
    return resultado


def tabla_bootstrap_latex(resultados):
    nombres = {'c1': '$c_1$ [MPa]', 'c2': '$c_2$ [MPa]', 'mu': '$\\mu$', 'psi': '$\\psi$ [°]'}
    nd = {'c1': 1, 'c2': 0, 'mu': 2, 'psi': 1}
    lineas = []
    for clave, r in resultados.items():
        if 'bootstrap' not in r:
            continue
        b = r['bootstrap']
        lineas.append(f"\t\\multicolumn{{7}}{{l}}{{\\textbf{{Formación {FORMACIONES[clave]['nombre']}}}}} \\\\ \\midrule")
        for el, pars in [('M', ['c1', 'c2', 'mu']), ('S2', ['c1', 'c2', 'mu', 'psi']), ('S1', ['c1', 'c2', 'mu', 'psi'])]:
            etq = {'M': '$M$', 'S2': '$S_2$', 'S1': '$S_1$'}[el]
            for i, par in enumerate(pars):
                x = b[f'{par}_{el}']
                cab = f"\\multirow{{{len(pars)}}}{{*}}{{{etq}}}" if i == 0 else ""
                lineas.append(f"\t{cab} & {nombres[par]} & {fmt(x['Media'], nd[par])} & {fmt(x['Desv_Est'], nd[par])} & "
                              f"{fmt(x['Mediana'], nd[par])} & {fmt(x['IC_2.5'], nd[par])} -- {fmt(x['IC_97.5'], nd[par])} & "
                              f"{fmt(100 * x['Frac_en_limite'], 0)} \\\\")
            lineas.append("\t\\cmidrule(lr){1-7}" if el != 'S1' else "\t\\midrule")
    if not lineas:
        return ""
    lineas[-1] = lineas[-1].replace("\\midrule", "")
    return ("\\begin{small}\n\\setlength{\\tabcolsep}{5pt}\n\\begin{longtable}{lcccccc}\n"
            f"\t\\caption{{Análisis \\textit{{bootstrap}} residual por bloques ($B={max(r.get('B', 0) for r in resultados.values())}$, bloques de {LARGO_BLOQUE} puntos): "
            "media, desvío estándar $\\sigma$, mediana, intervalo de confianza del 95\\% (percentiles) y porcentaje de réplicas "
            "en el límite del rango de búsqueda.} \\label{boot_res} \\\\\n"
            "\t\\toprule\n\t\\textbf{Elemento} & \\textbf{Parámetro} & \\textbf{Media} & \\textbf{$\\sigma$} & "
            "\\textbf{Mediana} & \\textbf{IC 95\\%} & \\textbf{\\% lím.} \\\\ \\midrule\n\t\\endfirsthead\n"
            "\t\\toprule\n\t\\textbf{Elemento} & \\textbf{Parámetro} & \\textbf{Media} & \\textbf{$\\sigma$} & "
            "\\textbf{Mediana} & \\textbf{IC 95\\%} & \\textbf{\\% lím.} \\\\ \\midrule\n\t\\endhead\n"
            "\t\\bottomrule\n\t\\endlastfoot\n" + "\n".join(lineas) + "\n\\end{longtable}\n\\end{small}\n")


def tabla_latex(resultados):
    filas = []
    for clave, r in resultados.items():
        nombre = FORMACIONES[clave]['nombre']
        lim = dict(zip(ETIQUETAS, r['en_limite'].values()))
        def cel(el, k, nd):
            v = r[el][k]
            etq = {'matriz': 'M', 's2': 'S2', 's1': 'S1'}[el]
            s = fmt(v, nd)
            return s + '$^*$' if lim[f'{k}_{etq}'] else s
        filas.append(f"\t\\multirow{{3}}{{*}}{{\\textbf{{{nombre}}}}}\n"
                     f"\t& $M$   & {cel('matriz','c1',2)} & {cel('matriz','c2',0)} & {cel('matriz','mu',2)} & - \\\\\n"
                     f"\t& $S_2$ & {cel('s2','c1',2)} & {cel('s2','c2',0)} & {cel('s2','mu',2)} & {cel('s2','psi',1)} \\\\\n"
                     f"\t& $S_1$ & {cel('s1','c1',2)} & {cel('s1','c2',0)} & {cel('s1','mu',2)} & {cel('s1','psi',1)} \\\\")
    cuerpo = "\n\t\\midrule\n".join(filas)
    return ("\\begin{table}[h!]\n\t\\centering\n\t\\caption{Parámetros óptimos calibrados. "
            "$^*$: valor en el límite del rango de búsqueda.}\n\t\\label{calibr_res}\n"
            "\t\\renewcommand{\\arraystretch}{1.5}\n\t\\small\n\t\\begin{tabular}{ll cccc}\n\t\\toprule\n"
            "\t\\textbf{Formación} & \\textbf{Elemento} & \\textbf{$c_1$ [MPa]} & \\textbf{$c_2$ [MPa]} "
            "& \\textbf{$\\mu$} & \\textbf{$\\psi$ [°]} \\\\\n\t\\midrule\n"
            + cuerpo + "\n\t\\bottomrule\n\t\\end{tabular}\n\\end{table}\n")


# 4. EJECUCIÓN
if __name__ == "__main__":
    previos = {}
    if os.path.exists(ARCHIVO_PARAMS):
        with open(ARCHIVO_PARAMS, encoding='utf-8') as f:
            previos = json.load(f)

    nuevos = {k: procesar(k, FORMACIONES[k], {} if CALIBRAR_DE_CERO else previos) for k in FORMACIONES_A_CORRER}
    resultados = {k: nuevos.get(k, previos.get(k)) for k in FORMACIONES if k in nuevos or k in previos}

    with open(ARCHIVO_PARAMS, 'w', encoding='utf-8') as f:
        json.dump(resultados, f, indent=4, ensure_ascii=False)

    filas = []
    for k, r in resultados.items():
        for el, nom in [('matriz', 'M'), ('s2', 'S2'), ('s1', 'S1')]:
            for par, v in r[el].items():
                filas.append({'formacion': FORMACIONES[k]['nombre'], 'elemento': nom, 'parametro': par,
                              'valor': v, 'en_limite': r['en_limite'][f'{par}_{nom}']})
    pd.DataFrame(filas).to_csv('resumen_calibracion.csv', index=False)
    with open('tabla_calibracion.tex', 'w', encoding='utf-8') as f:
        f.write(tabla_latex(resultados))
    tb = tabla_bootstrap_latex(resultados)
    if tb:
        with open('tabla_bootstrap.tex', 'w', encoding='utf-8') as f:
            f.write(tb)
    print("\n[OK] calibracion_final.json, resumen_calibracion.csv, tabla_calibracion.tex y gráficos por formación.")
