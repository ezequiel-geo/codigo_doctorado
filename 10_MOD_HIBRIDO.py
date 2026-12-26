"""
Modelo híbrido (física diferenciable) con validación anidada dejando una muestra afuera.

Física: modelo de plasticidad de 4_MODELO_PLAST.py sin confinamiento
    ε(q) = q/E + a_M·max(q − qc_M, 0) + a_S2·max(q − qc_S2, 0) + a_S1·max(q − qc_S1, 0)
    La UCS es la tensión q para la que ε(q) = ε_ucs.

Regresiones: tres regresiones lineales (matriz, S2 y S1) ajustan c1 y c2 de cada mecanismo dentro del
intervalo de confianza del 95 % del bootstrap de la calibración (calibracion_final.json).

Uso:
    python 10_MOD_HIBRIDO.py                   validación, modelo final y figuras
    python 10_MOD_HIBRIDO.py --solo-graficos   solo figuras, con las predicciones guardadas
"""
import json, os, sys
import numpy as np, pandas as pd, torch, torch.nn as nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

torch.set_num_threads(1)
COEF_A = {0: 47.76, 1: 17.86}     # 0 = Napostá, 1 = Lolén
ARCHIVO_CALIB = 'calibracion_final.json'
CAL = json.load(open(ARCHIVO_CALIB, encoding='utf-8'))
E_GPA = {0: float(CAL['N']['E_repr']), 1: float(CAL['L']['E_repr'])}     # E representativo
EPS = {0: float(CAL['N']['eps_ucs']), 1: float(CAL['L']['eps_ucs'])}     # deformación de la UCS
ARCHIVO_RES = 'resultados_hibrido_plast_ic_loso.csv'
EXP_B = 0.25
EPOCAS, LR = 1000, 0.05

GRID = {   # λM: regularización de los pesos de la matriz
    'λM=1e4': dict(lam_M=1e4, lam_F=1e5),
    'λM=3e3': dict(lam_M=3e3, lam_F=1e5),
}


# MODELO FÍSICO
class FisicaPlastica(nn.Module):
    def __init__(self, E_gpa, p_calib_n, p_calib_l, dscale=1.0, eps=EPS):
        super().__init__()
        self.dscale = dscale
        self.register_buffer('E', torch.tensor([E_gpa[0] * 1e9, E_gpa[1] * 1e9], dtype=torch.float32))
        self.register_buffer('eps', torch.tensor([eps[0], eps[1]], dtype=torch.float32))

        def par(grupo, clave):
            return torch.tensor([p_calib_n[grupo][clave], p_calib_l[grupo][clave]], dtype=torch.float32)

        for g, pref in [('matriz', 'M'), ('s2', 'S2'), ('s1', 'S1')]:
            self.register_buffer(f'mu_{pref}', par(g, 'mu'))
            self.register_buffer(f'c2_{pref}', par(g, 'c2'))
            self.register_buffer(f'c1_{pref}', par(g, 'c1'))
            if g != 'matriz':
                self.register_buffer(f'psi_{pref}', par(g, 'psi'))

        self.ml_M = nn.Linear(4, 1)
        self.ml_S2 = nn.Linear(2, 1)
        self.ml_S1 = nn.Linear(2, 1)
        for capa in self.capas_ml():
            nn.init.normal_(capa.weight, mean=0.0, std=1e-3)
            nn.init.zeros_(capa.bias)

    def capas_ml(self):
        return [self.ml_M, self.ml_S2, self.ml_S1]

    # Matriz
    @staticmethod
    def _matriz(c1, mu, c2):
        phi = torch.atan(mu)
        qc = 2 * c1 * 1e6 * torch.cos(phi) / (1 - torch.sin(phi))
        a = (1 - torch.sin(phi)) / (4 * c2 * 1e6)               # ε_p = a·(q − qc)
        return qc, a

    # Foliaciones
    @staticmethod
    def _foliacion(c1, mu, c2, psi_deg, ang_deg):
        th = torch.deg2rad(90.0 - ang_deg)
        s, c = torch.abs(torch.sin(th)), torch.cos(th)
        den = s * c - mu * c ** 2
        desliza = den > 1e-6                                    # si no, el plano no desliza
        den_s = torch.where(desliza, den, torch.ones_like(den))
        qc = c1 * 1e6 / den_s
        g = torch.clamp(s * c - torch.tan(torch.deg2rad(psi_deg)) * c ** 2, min=0.0)
        a = den_s * g / (c2 * 1e6)                              # ε_p = a·(q − qc)
        return qc, a, desliza

    def forward(self, x_M, x_S2, x_S1, alfa, beta, formacion_ids, mS2, mS1, return_modos=False):
        idx = formacion_ids.long()
        ff = idx.unsqueeze(1).float()
        S = self.dscale
        delta_c_M = S * torch.tanh(self.ml_M(torch.cat([x_M, ff], dim=1)).view(-1))
        delta_c_S2 = S * torch.tanh(self.ml_S2(torch.cat([x_S2, ff], dim=1)).view(-1))
        delta_c_S1 = S * torch.tanh(self.ml_S1(torch.cat([x_S1, ff], dim=1)).view(-1))

        E, eps = self.E[idx], self.eps[idx]
        cm = self.c1_M[idx] * torch.exp(delta_c_M)               # c1 efectivo
        c1_s2 = self.c1_S2[idx] * torch.exp(delta_c_S2)
        c1_s1 = self.c1_S1[idx] * torch.exp(delta_c_S1)

        qc_m, a_m = self._matriz(cm, self.mu_M[idx], self.c2_M[idx])
        qc_s2, a_s2, ok_s2 = self._foliacion(c1_s2, self.mu_S2[idx], self.c2_S2[idx], self.psi_S2[idx], alfa)
        qc_s1, a_s1, ok_s1 = self._foliacion(c1_s1, self.mu_S1[idx], self.c2_S1[idx], self.psi_S1[idx], beta)
        ok_s2, ok_s1 = ok_s2 & mS2, ok_s1 & mS1                        # foliación ausente o sin θ: no aporta
        cero = torch.zeros_like(a_s2)
        a_s2, a_s1 = torch.where(ok_s2, a_s2, cero), torch.where(ok_s1, a_s1, cero)
        qc_s2z, qc_s1z = torch.where(ok_s2, qc_s2, cero), torch.where(ok_s1, qc_s1, cero)

        # ε(q) es lineal por tramos y creciente: la UCS es el mínimo de las raíces de cada recta
        candidatos = []
        for sm in (0.0, 1.0):
            for on_s2 in (0.0, 1.0):
                for on_s1 in (0.0, 1.0):
                    num = eps + sm * a_m * qc_m + on_s2 * a_s2 * qc_s2z + on_s1 * a_s1 * qc_s1z
                    dnm = 1.0 / E + sm * a_m + on_s2 * a_s2 + on_s1 * a_s1
                    candidatos.append(num / dnm)
        ucs = torch.min(torch.stack(candidatos), dim=0).values

        if return_modos:      # qc de cada mecanismo y UCS [MPa]; 7500 = no desliza
            lejos = torch.full_like(qc_s2, 7500e6)
            return torch.stack([qc_m, torch.where(ok_s2, qc_s2, lejos), torch.where(ok_s1, qc_s1, lejos), ucs]) / 1e6
        return ucs / 1e6


# MODELO HÍBRIDO
MECS = [('matriz', 'M', 'M'), ('s2', 'S2', 'S2'), ('s1', 'S1', 'S1')]   # (clave JSON, etiqueta bootstrap, sufijo)
PARES = ('c1', 'c2')


def _rango(cal_f, clave, etq, par):
    """(lo, hi, z0) en escala lineal (c1) o logarítmica (c2), del IC 95 % del bootstrap."""
    b = cal_f['bootstrap'][f'{par}_{etq}']
    lab = cal_f[clave][par]
    lo, hi = min(b['IC_2.5'], lab), max(b['IC_97.5'], lab)
    f = np.log if par == 'c2' else (lambda x: x)
    fr = float(np.clip((f(lab) - f(lo)) / (f(hi) - f(lo)), 1e-3, 1 - 1e-3))
    return f(lo), f(hi), float(np.log(fr / (1 - fr)))


class HibridoPropio(nn.Module):
    def __init__(self, E_gpa, p_calib_n, p_calib_l, dscale=None, eps=EPS):
        super().__init__()
        self.fis = FisicaPlastica(E_gpa, p_calib_n, p_calib_l, eps=eps)
        for c in self.fis.capas_ml():
            c.requires_grad_(False)
        self.ml_M, self.ml_S2, self.ml_S1 = nn.Linear(4, 2), nn.Linear(2, 2), nn.Linear(2, 2)
        for c in self.capas_ml():
            nn.init.normal_(c.weight, mean=0.0, std=1e-3)
            nn.init.zeros_(c.bias)
        for clave, etq, suf in MECS:
            for par in PARES:
                r = [_rango(p, clave, etq, par) for p in (p_calib_n, p_calib_l)]
                for i, nom in enumerate(('lo', 'hi', 'z0')):
                    self.register_buffer(f'{nom}_{par}_{suf}', torch.tensor([r[0][i], r[1][i]], dtype=torch.float32))

    def capas_ml(self):
        return [self.ml_M, self.ml_S2, self.ml_S1]

    def valores(self, x_M, x_S2, x_S1, idx):
        """parámetros efectivos por fila: {('c1'|'c2', 'M'|'S2'|'S1'): tensor} en MPa."""
        ff = idx.unsqueeze(1).float()
        out = {}
        for (clave, etq, suf), capa, x in zip(MECS, self.capas_ml(), (x_M, x_S2, x_S1)):
            z = capa(torch.cat([x, ff], dim=1))
            for i, par in enumerate(PARES):
                lo, hi, z0 = (getattr(self, f'{n}_{par}_{suf}')[idx] for n in ('lo', 'hi', 'z0'))
                u = lo + (hi - lo) * torch.sigmoid(z[:, i] + z0)
                out[(par, suf)] = torch.exp(u) if par == 'c2' else u
        out[('c1', 'S2')] = torch.minimum(out[('c1', 'S2')], out[('c1', 'M')])     # c1 de las foliaciones <= c1 de la matriz
        out[('c1', 'S1')] = torch.minimum(out[('c1', 'S1')], out[('c1', 'M')])
        return out

    def forward(self, x_M, x_S2, x_S1, alfa, beta, formacion_ids, mS2, mS1, return_modos=False):
        idx = formacion_ids.long()
        P = self.valores(x_M, x_S2, x_S1, idx)
        f = self.fis
        E, eps = f.E[idx], f.eps[idx]
        qc_m, a_m = f._matriz(P[('c1', 'M')], f.mu_M[idx], P[('c2', 'M')])
        qc_s2, a_s2, ok_s2 = f._foliacion(P[('c1', 'S2')], f.mu_S2[idx], P[('c2', 'S2')], f.psi_S2[idx], alfa)
        qc_s1, a_s1, ok_s1 = f._foliacion(P[('c1', 'S1')], f.mu_S1[idx], P[('c2', 'S1')], f.psi_S1[idx], beta)
        ok_s2, ok_s1 = ok_s2 & mS2, ok_s1 & mS1
        cero = torch.zeros_like(a_s2)
        a_s2, a_s1 = torch.where(ok_s2, a_s2, cero), torch.where(ok_s1, a_s1, cero)
        qc_s2z, qc_s1z = torch.where(ok_s2, qc_s2, cero), torch.where(ok_s1, qc_s1, cero)
        candidatos = []
        for sm in (0.0, 1.0):
            for on_s2 in (0.0, 1.0):
                for on_s1 in (0.0, 1.0):
                    num = eps + sm * a_m * qc_m + on_s2 * a_s2 * qc_s2z + on_s1 * a_s1 * qc_s1z
                    dnm = 1.0 / E + sm * a_m + on_s2 * a_s2 + on_s1 * a_s1
                    candidatos.append(num / dnm)
        ucs = torch.min(torch.stack(candidatos), dim=0).values
        if return_modos:
            lejos = torch.full_like(qc_s2, 7500e6)
            return torch.stack([qc_m, torch.where(ok_s2, qc_s2, lejos), torch.where(ok_s1, qc_s1, lejos), ucs]) / 1e6
        return ucs / 1e6


# DATOS
def cargar_datos():
    df = pd.read_csv('param_modelo.csv', sep=';', decimal=',') if os.path.exists('param_modelo.csv') \
        else pd.read_excel('param_modelo.xlsx')
    for nuevo, viejo in [('S_S2[mm]', 'S_F1[mm]'), ('S_S1[mm]', 'S_F2[mm]')]:
        if nuevo not in df.columns and viejo in df.columns:
            df[nuevo] = df[viejo]
    df['f'] = df['formacion'].astype(str).str.strip().str.lower()
    df = df[df['f'].isin(['n', 'l']) & (df['R'] > 0)].reset_index(drop=True)
    df['form'] = (df['f'] == 'l').astype(int)
    df['A'] = df['form'].map(COEF_A)
    df['ucs'] = df['A'] * df['R'] ** EXP_B
    df['mS2'] = df['S_S2[mm]'].notna()
    df['mS1'] = df['S_S1[mm]'].notna() & df['theta'].notna()
    return df


def tensores(df_ref, df):
    """estandariza `df` con estadísticos de `df_ref` calculados sobre muestras únicas, ignorando NaN."""
    def z(cols):
        out = []
        for c in cols:
            u = df_ref.drop_duplicates('muestra')[c].dropna()
            sd = u.std() if (len(u) > 1 and u.std() > 0) else 1.0
            out.append(((df[c] - u.mean()) / sd).fillna(0.0).values)   # NaN: media del entrenamiento
        return torch.tensor(np.stack(out, 1), dtype=torch.float32)

    T = lambda c: torch.tensor(df[c].values, dtype=torch.float32)
    alfa = T('alfa')
    th = torch.tensor(df['theta'].fillna(0).values, dtype=torch.float32)   # en esas filas mS1 = False
    return dict(xM=z(['TC', 'S', 'e_s']), xS2=z(['S_S2[mm]']), xS1=z(['S_S1[mm]']), alfa=alfa, beta=alfa + th,
                form=torch.tensor(df['form'].values, dtype=torch.long),
                mS2=torch.tensor(df['mS2'].values), mS1=torch.tensor(df['mS1'].values),
                A=T('A'), ucs=T('ucs'))


def correr(m, d, **kw):
    return m(d['xM'], d['xS2'], d['xS1'], d['alfa'], d['beta'], d['form'], d['mS2'], d['mS1'], **kw)


def a_R(ucs_mpa, A):
    return (ucs_mpa / A) ** (1.0 / EXP_B)


def metricas(y, p):
    return (np.mean(np.abs(y - p)), np.sqrt(np.mean((y - p) ** 2)),
            1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def mecanismos_activos(modos):
    """modos (4, N) = qc_M, qc_S2, qc_S1, UCS [MPa]. True donde el mecanismo fluyó antes de llegar a la UCS."""
    m = np.asarray(modos)
    return m[:3] < m[3] - 1e-3


def conteo_activos(act):
    """filas donde fluye cada mecanismo y filas sin ninguno (respuesta elástica hasta la UCS)."""
    return [int(act[0].sum()), int(act[1].sum()), int(act[2].sum()), int((~act.any(axis=0)).sum())]


def entrenar(cal_n, cal_l, tr, lam_M, lam_F, semilla=0):
    torch.manual_seed(semilla)
    m = HibridoPropio(E_GPA, cal_n, cal_l)
    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=LR)
    for _ in range(EPOCAS):
        opt.zero_grad()
        loss = torch.mean((correr(m, tr) - tr['ucs']) ** 2)                     # MSE sobre UCS [MPa]
        loss = loss + lam_M * (m.ml_M.weight[:, :-1] ** 2).sum() \
                    + lam_F * ((m.ml_S2.weight[:, :-1] ** 2).sum() + (m.ml_S1.weight[:, :-1] ** 2).sum())
        loss.backward()
        opt.step()
    m.eval()
    return m


def predecir_muestra(cal_n, cal_l, df, s_, cfg):
    """entrena con df sin la muestra s_ y predice R de s_ (modelo híbrido y física sola)."""
    te = (df['muestra'] == s_).values
    tr_d, te_d = df[~te].reset_index(drop=True), df[te].reset_index(drop=True)
    tr, ts = tensores(tr_d, tr_d), tensores(tr_d, te_d)
    m = entrenar(cal_n, cal_l, tr, **cfg)
    with torch.no_grad():
        return te, a_R(correr(m, ts), ts['A']).numpy()


def loso_config(cal_n, cal_l, df, cfg):
    p = np.zeros(len(df))
    for s_ in df['muestra'].unique():
        te, pr = predecir_muestra(cal_n, cal_l, df, s_, cfg)
        p[te] = pr
    return p


# GRÁFICOS
SUPERFICIE, TINTA, TINTA2, GRILLA, EJE = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df', '#b9b8b2'
COL_FORM = {0: '#2a78d6', 1: '#eb6834'}
NOM_FORM = {0: 'Napostá', 1: 'Lolén'}
_c = lambda v, nd=2: f"{v:.{nd}f}".replace('.', ',')
COL_MODELO = {'base': '#b9b8b2', 'fis': '#6250d6', 'hib': '#1baf7a'}
RAMPA_SEQ = ['#cde2fb', '#9ec5f4', '#6da7ec', '#3987e5', '#256abf', '#184f95', '#0d366b']


def _estilo(ax):
    ax.set_facecolor(SUPERFICIE)
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
    for s in ['left', 'bottom']:
        ax.spines[s].set_color(EJE)
    ax.tick_params(colors=TINTA2, labelsize=9)
    ax.grid(True, color=GRILLA, linewidth=0.8)
    ax.set_axisbelow(True)


def fig_paridad(df, y, preds, archivo):
    """R real vs R predicho: física sola vs híbrido, paneles con ejes idénticos."""
    from matplotlib.lines import Line2D
    paneles = [('Modelo físico', preds['fis']),
               ('Modelo híbrido', preds['hib'])]
    todos = np.concatenate([y] + [p for _, p in paneles])
    lo, hi = np.floor(todos.min() - 3), np.ceil(todos.max() + 3)
    fig, axs = plt.subplots(1, 2, figsize=(11, 6.0), sharex=True, sharey=True, facecolor=SUPERFICIE)
    kN, kL = (df.form == 0).values, (df.form == 1).values
    for ax, (tit, pr) in zip(axs, paneles):
        _estilo(ax)
        ax.plot([lo, hi], [lo, hi], color=TINTA2, linestyle=(0, (4, 3)), linewidth=1.2, zorder=1)
        for f in (0, 1):
            k = (df.form == f).values
            ax.scatter(y[k], pr[k], s=64, color=COL_FORM[f], edgecolor=SUPERFICIE, linewidth=1.4, zorder=3)
        mae, _, r2 = metricas(y, pr)
        ax.text(0.03, 0.97, f"MAE = {_c(mae)} · $R^2$ = {_c(r2)}\nMAE Napostá = {_c(np.abs(y - pr)[kN].mean())} · "
                            f"MAE Lolén = {_c(np.abs(y - pr)[kL].mean())}",
                transform=ax.transAxes, ha='left', va='top', fontsize=9.5, color=TINTA2)
        ax.text(hi - 6, hi - 8.5, 'y = x', ha='left', va='top', fontsize=8.5, color=TINTA2, rotation=45,
                rotation_mode='anchor', transform_rotates_text=True)
        ax.set_title(tit, loc='left', fontsize=11, color=TINTA, fontweight='bold')
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect('equal', adjustable='box')
        ax.set_xlabel('$R$ medido', color=TINTA2)
    axs[0].set_ylabel('$R$ predicho', color=TINTA2)
    hs = [Line2D([], [], marker='o', linestyle='', markersize=8, color=COL_FORM[f], markeredgecolor=SUPERFICIE,
                 label=NOM_FORM[f]) for f in (0, 1)]
    fig.legend(handles=hs, loc='lower center', ncol=2, frameon=False, fontsize=10, labelcolor=TINTA2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(archivo, dpi=200, facecolor=SUPERFICIE)
    plt.close(fig)


def fig_error_muestra(df, y, preds, archivo):
    """MAE en R por muestra (muestra dejada afuera): física sola vs híbrido."""
    from matplotlib.patches import Patch
    orden = df.drop_duplicates('muestra').sort_values('form', kind='stable')
    claves = [('fis', 'Modelo físico'), ('hib', 'Modelo híbrido')]
    err = {c: pd.Series(np.abs(y - preds[c]), index=df.index).groupby(df['muestra']).mean() for c, _ in claves}
    nfil = df.groupby('muestra').size()
    fig, axs = plt.subplots(1, 2, figsize=(13, 5), sharey=True, facecolor=SUPERFICIE)
    ancho = 0.36
    for ax, f in zip(axs, (0, 1)):
        _estilo(ax)
        ms = list(orden[orden.form == f].muestra)
        for j, (c, _) in enumerate(claves):
            xs = np.arange(len(ms)) + (j - 0.5) * (ancho + 0.03)
            vals = err[c].loc[ms].values
            ax.bar(xs, vals, width=ancho, color=COL_MODELO[c], edgecolor=SUPERFICIE, linewidth=1.6, zorder=3)
            for x, v in zip(xs, vals):
                ax.text(x, v + 0.4, _c(v, 1), ha='center', va='bottom', fontsize=8.5, color=TINTA2)
        ax.set_xticks(range(len(ms)))
        ax.set_xticklabels([f"{m}\n(n={nfil[m]})" for m in ms], fontsize=9)
        ax.set_title(NOM_FORM[f], loc='left', fontsize=11, color=TINTA, fontweight='bold')
        ax.grid(False, axis='x')
    axs[0].set_ylabel('Error absoluto medio en $R$', color=TINTA2)
    fig.legend(handles=[Patch(facecolor=COL_MODELO[c], label=n) for c, n in claves], loc='lower center',
               ncol=2, frameon=False, fontsize=10, labelcolor=TINTA2)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(archivo, dpi=200, facecolor=SUPERFICIE)
    plt.close(fig)


def fig_modos(df, todo, modelos, archivo):
    """Por fila: tensión de fluencia qc de cada mecanismo, cuáles fluyen antes de ε_UCS, UCS modelo y UCS de campo.
    Si ningún mecanismo fluye antes de ε_UCS, el modelo no predice la falla: se indica "sin falla" (devuelve E·ε_UCS)."""
    from matplotlib.patches import Patch, Rectangle
    q = {}
    for nom, mod in modelos:
        with torch.no_grad():
            q[nom] = correr(mod, todo, return_modos=True).numpy()          # qc_M, qc_S2, qc_S1, UCS
    col_fluye, col_no, col_ucs, col_sin = '#c9ece0', '#efeeea', '#dfe9f7', '#f6e2cf'
    fig, axs = plt.subplots(2, 2, figsize=(12.5, 13.2), facecolor=SUPERFICIE,
                            gridspec_kw=dict(hspace=0.30, wspace=0.30))
    for r, (nom, _) in enumerate(modelos):
        for c, f in enumerate((0, 1)):
            ax = axs[r, c]
            ax.set_facecolor(SUPERFICIE)
            idx = np.where(df.form.values == f)[0]
            M = q[nom][:, idx]
            act = mecanismos_activos(M)
            for i in range(len(idx)):
                for j in range(3):
                    existe = M[j, i] < 7000
                    fl = bool(act[j, i]) and existe
                    ax.add_patch(Rectangle((j, i), 1, 1, facecolor=col_fluye if fl else col_no,
                                           edgecolor=SUPERFICIE, linewidth=2.2))
                    ax.text(j + 0.5, i + 0.5, _c(M[j, i], 1) if existe else '—', ha='center', va='center',
                            fontsize=8.8, color=TINTA, fontweight='bold' if fl else 'normal')
                    if fl:
                        ax.add_patch(Rectangle((j + 0.04, i + 0.04), 0.92, 0.92, fill=False, edgecolor=TINTA,
                                               linewidth=1.8))
                falla = bool(act[:, i].any())
                ax.add_patch(Rectangle((3.3, i), 1, 1, facecolor=col_ucs if falla else col_sin,
                                       edgecolor=SUPERFICIE, linewidth=2.2))
                ax.text(3.8, i + 0.5, _c(M[3, i], 1) if falla else 'sin falla', ha='center', va='center',
                        fontsize=8.8, color=TINTA, style='normal' if falla else 'italic')
                ax.add_patch(Rectangle((4.4, i), 1, 1, facecolor=col_no, edgecolor=SUPERFICIE, linewidth=2.2))
                ax.text(4.9, i + 0.5, _c(df.ucs.values[idx][i], 1), ha='center', va='center', fontsize=8.8, color=TINTA)
            n = len(idx)
            ax.set_xlim(-0.05, 5.45); ax.set_ylim(n, 0)
            ax.set_xticks([0.5, 1.5, 2.5, 3.8, 4.9])
            ax.set_xticklabels(['$q_{c,M}$', '$q_{c,S_2}$', '$q_{c,S_1}$', 'UCS\nmodelo', 'UCS campo\n($A\\,R^{1/4}$)'],
                               fontsize=9, color=TINTA2)
            ax.xaxis.tick_top()
            ax.set_yticks(np.arange(n) + 0.5)
            ax.set_yticklabels([f"{df.muestra.values[i]}  α={df.alfa.values[i]:.0f}°" for i in idx],
                               fontsize=8.8, color=TINTA2)
            ax.tick_params(length=0)
            for s in ax.spines.values():
                s.set_visible(False)
            cnt = conteo_activos(act)
            ax.set_title(f"{NOM_FORM[f]} · {nom}", loc='left', fontsize=11, color=TINTA, fontweight='bold', pad=34)
            ax.set_xlabel(f"Fluyen antes de $\\varepsilon_{{UCS}}$: matriz {cnt[0]} · $S_2$ {cnt[1]} · $S_1$ {cnt[2]} · "
                          f"ninguno (sin falla) {cnt[3]}  (de {n} mediciones)", fontsize=9.5, color=TINTA2)
    fig.legend(handles=[Patch(facecolor=col_fluye, edgecolor=TINTA, label='Fluye antes de alcanzar $\\varepsilon_{UCS}$'),
                        Patch(facecolor=col_no, label='No fluye'),
                        Patch(facecolor=col_ucs, label='UCS del modelo'),
                        Patch(facecolor=col_sin, label='Sin falla (ningún mecanismo fluye)')],
               loc='lower center', ncol=4, frameon=False, fontsize=9.5, labelcolor=TINTA2, bbox_to_anchor=(0.5, 0.03))
    fig.text(0.5, 0.012, "Valores en MPa. — = el plano no desliza (ángulo) o la foliación no está medida. "
             f"Sin falla: el modelo no predice la falla y devuelve $E\\,\\varepsilon_{{UCS}}$ "
             f"({_c(E_GPA[1] * 1e3 * EPS[1], 1)} MPa en Lolén).", fontsize=9, color=TINTA2, ha='center')
    fig.savefig(archivo, dpi=200, facecolor=SUPERFICIE, bbox_inches='tight')
    plt.close(fig)


def fig_respuesta_angular(df, base, final, nombre_final, archivo):
    """R en función de α para cada muestra: medido, física sola y híbrido final (curvas continuas)."""
    from matplotlib.lines import Line2D
    grilla = np.arange(0.0, 90.5, 1.0)
    orden = df.drop_duplicates('muestra').sort_values('form', kind='stable').muestra.tolist()
    ncol = 3
    nfil = int(np.ceil(len(orden) / ncol))
    fig, axs = plt.subplots(nfil, ncol, figsize=(13, 3.1 * nfil + 0.8), facecolor=SUPERFICIE, squeeze=False)
    ylim = {}
    for f in (0, 1):
        sub = df[df.form == f]
        ylim[f] = (0, 80) if f == 0 else (0, 70)
    for ax, m in zip(axs.flat, orden):
        _estilo(ax)
        filas = df[df.muestra == m]
        f = int(filas.form.iloc[0])
        rep = pd.concat([filas.iloc[[0]]] * len(grilla), ignore_index=True)
        rep['alfa'] = grilla
        d = tensores(df, rep)
        with torch.no_grad():
            r_fis = a_R(correr(base, d), d['A']).numpy()
            r_hib = a_R(correr(final, d), d['A']).numpy()
        ax.plot(grilla, r_fis, color=COL_MODELO['fis'], linewidth=2, linestyle=(0, (5, 3)), zorder=2)
        ax.plot(grilla, r_hib, color=COL_MODELO['hib'], linewidth=2, zorder=3)
        ax.scatter(filas.alfa, filas.R, s=60, color=TINTA, edgecolor=SUPERFICIE, linewidth=1.4, zorder=4)
        th = filas.theta.iloc[0]
        extra = f"θ={th:.0f}°" if pd.notna(th) else "sin θ: S1 inactiva"
        if pd.isna(filas['S_S2[mm]'].iloc[0]):
            extra = "sin S2 ni S1 medidas"
        ax.set_title(f"{NOM_FORM[f]} · {m}  ({extra})", loc='left', fontsize=10, color=TINTA, fontweight='bold')
        ax.set_xlim(-3, 93); ax.set_xticks([0, 30, 60, 90]); ax.set_ylim(*ylim[f])
    for ax in axs.flat[len(orden):]:
        ax.set_visible(False)
    for ax in axs[-1]:
        ax.set_xlabel('α (°)', color=TINTA2)
    for ax in axs[:, 0]:
        ax.set_ylabel('R', color=TINTA2)
    hs = [Line2D([], [], marker='o', linestyle='', markersize=8, color=TINTA, markeredgecolor=SUPERFICIE, label='$R$ medido'),
          Line2D([], [], color=COL_MODELO['fis'], linewidth=2, linestyle=(0, (5, 3)), label='Modelo físico'),
          Line2D([], [], color=COL_MODELO['hib'], linewidth=2, label='Modelo híbrido (todas las muestras)')]
    fig.legend(handles=hs, loc='lower center', ncol=3, frameon=False, fontsize=10, labelcolor=TINTA2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(archivo, dpi=200, facecolor=SUPERFICIE)
    plt.close(fig)


def graficar(df, todo, base, final, pred_base, pred_fis, pred_hib, nombre_final):
    y = df['R'].values
    preds = {'base': pred_base, 'fis': pred_fis, 'hib': pred_hib}
    fig_paridad(df, y, preds, 'Fig1_paridad_fisica_vs_hibrido.png')
    fig_error_muestra(df, y, preds, 'Fig2_error_por_muestra.png')
    fig_modos(df, todo, [('Modelo físico', base), ('Modelo híbrido (todas las muestras)', final)],
              'Fig3_mecanismos_por_fila.png')
    fig_respuesta_angular(df, base, final, nombre_final, 'Fig4_respuesta_angular.png')
    print("Guardados: Fig1_paridad_fisica_vs_hibrido.png, Fig2_error_por_muestra.png, Fig3_mecanismos_por_fila.png, "
          "Fig4_respuesta_angular.png")


# EJECUCIÓN
if __name__ == '__main__':
    cal_n, cal_l = CAL['N'], CAL['L']
    print(f"Física: modelo plástico | E = {E_GPA[0]:.2f} / {E_GPA[1]:.2f} GPa | ε_ucs = {EPS[0]:.5f} / {EPS[1]:.5f} "
          f"(Naposta / Lolén)")
    df = cargar_datos()
    y = df['R'].values
    muestras = df['muestra'].unique()
    print(f"Filas: {len(df)} | muestras independientes: {len(muestras)} | "
          f"foliación S2 presente: {int(df.mS2.sum())} filas | S1 con geometría: {int(df.mS1.sum())} filas")

    todo = tensores(df, df)

    # Mecanismos activos en el modelo físico
    base = FisicaPlastica(E_GPA, cal_n, cal_l)
    with torch.no_grad():
        modos = correr(base, todo, return_modos=True)
    act = mecanismos_activos(modos.numpy())
    print("\nMecanismos que fluyen antes de la UCS, física sola (matriz, S2, S1, ninguno):")
    for f, nom in [(0, 'Naposta'), (1, 'Lolén')]:
        k = (df.form == f).values
        print(f"   {nom:8s}", conteo_activos(act[:, k]))

    # R mínimo que admite el modelo (c1 -> 0)
    piso = FisicaPlastica(E_GPA, cal_n, cal_l)
    for b in ['c1_M', 'c1_S2', 'c1_S1']:
        getattr(piso, b).fill_(1e-9)
    with torch.no_grad():
        u_piso = correr(piso, todo).numpy()
    R_piso = a_R(torch.tensor(u_piso), todo['A']).numpy()
    print("\nR mínimo del modelo físico (c1 -> 0 en los tres mecanismos) y R medido:")
    for f, nom in [(0, 'Naposta'), (1, 'Lolén')]:
        k = (df.form == f).values
        print(f"   {nom:8s} R mínimo medio {R_piso[k].mean():5.1f} | R medido medio {y[k].mean():5.1f} | "
              f"mediciones con R menor que el mínimo: {int((y[k] < R_piso[k]).sum())}/{int(k.sum())}")

    # Referencias: media por formación y modelo físico
    pred_base, pred_fis = np.zeros(len(df)), np.zeros(len(df))
    for s_ in muestras:
        te = (df['muestra'] == s_).values
        for f in [0, 1]:
            mk = (df['form'] == f).values
            pred_base[te & mk] = y[~te & mk].mean()
    with torch.no_grad():
        pred_fis[:] = a_R(correr(base, todo), todo['A']).numpy()

    # Solo gráficos
    if '--solo-graficos' in sys.argv:
        prev = pd.read_csv(ARCHIVO_RES, sep=';', decimal=',')
        assert len(prev) == len(df) and np.allclose(prev['R'].values, y), "el CSV no coincide con los datos"
        nombre = json.load(open('config_final_ic.json'))['config']
        final = entrenar(cal_n, cal_l, todo, **GRID[nombre])
        graficar(df, todo, base, final, prev['R_baseline'].values, prev['R_fisica'].values,
                 prev['R_hibrido_anidado'].values, nombre)
        sys.exit(0)

    # Validación anidada
    nombres = list(GRID)
    pred_cfg = {n: np.zeros(len(df)) for n in nombres}
    pred_nest = np.zeros(len(df))
    elegido = {}
    inner_cache = {}
    for i, s_ in enumerate(muestras):
        te = (df['muestra'] == s_).values
        # predicción sobre la muestra excluida
        for n in nombres:
            pred_cfg[n][te] = predecir_muestra(cal_n, cal_l, df, s_, GRID[n])[1]
        # selección interna de la regularización
        df_in = df[~te].reset_index(drop=True)
        y_in = df_in['R'].values
        mae_in = {}
        for n in nombres:
            p_in = loso_config(cal_n, cal_l, df_in, GRID[n])
            mae_in[n] = np.mean(np.abs(y_in - p_in))
        mejor = min(mae_in, key=mae_in.get)
        elegido[s_] = mejor
        pred_nest[te] = pred_cfg[mejor][te]
        print(f"[{i + 1:2d}/12] muestra {s_:5s} -> config elegida (interna): {mejor:20s} "
              + ' '.join(f"{mae_in[n]:.2f}" for n in nombres), flush=True)

    # Métricas
    filas = [('Baseline (media por formación)', pred_base), ('Modelo físico (parámetros de laboratorio)', pred_fis)] \
            + [(f'Híbrido {n}', pred_cfg[n]) for n in nombres] + [('HÍBRIDO, selección ANIDADA', pred_nest)]
    print("\nVALIDACIÓN LEAVE-ONE-SAMPLE-OUT (escala R)")
    print("-" * 96)
    print(f"{'modelo':38s} {'MAE':>6s} {'RMSE':>6s} {'R²':>6s} | {'MAE Nap':>8s} {'MAE Lol':>8s}")
    print("-" * 96)
    kN, kL = (df.form == 0).values, (df.form == 1).values
    for nom, pr in filas:
        mae, rmse, r2 = metricas(y, pr)
        print(f"{nom:38s} {mae:6.2f} {rmse:6.2f} {r2:6.2f} | {np.abs(y - pr)[kN].mean():8.2f} {np.abs(y - pr)[kL].mean():8.2f}")
    print("-" * 96)
    print("Configs elegidas por pliegue:", {c: list(elegido.values()).count(c) for c in set(elegido.values())})

    # Modelo final (todos los datos)
    cfg_final = max(set(elegido.values()), key=list(elegido.values()).count)
    json.dump({'config': cfg_final}, open('config_final_ic.json', 'w'))
    final = entrenar(cal_n, cal_l, todo, **GRID[cfg_final])
    print(f"\nModelo final (todos los datos), config más elegida: {cfg_final}")
    with torch.no_grad():
        P = final.valores(todo['xM'], todo['xS2'], todo['xS1'], todo['form'].long())
        modos_f = correr(final, todo, return_modos=True)
    act_f = mecanismos_activos(modos_f.numpy())
    for f, nom, K in [(0, 'Naposta', 'N'), (1, 'Lolén', 'L')]:
        k = (df.form == f).values
        c = CAL[K]
        txt = " | ".join(f"{et}: c1 {c[cl]['c1']:.1f}->{P[('c1', su)][k].mean():.1f}  c2 {c[cl]['c2']:.0f}->{P[('c2', su)][k].mean():.0f}"
                         for cl, et, su in MECS)
        print(f"   {nom:8s} {txt}")
        print(f"   {'':8s} fluyen (M,S2,S1,ninguno) {conteo_activos(act_f[:, k])} | "
              f"c1_S <= c1_M en todas las filas: {bool((P[('c1','S2')] <= P[('c1','M')] + 1e-4).all() and (P[('c1','S1')] <= P[('c1','M')] + 1e-4).all())}")
    for nom, capa in [('ML matriz [TC,S,e_s,is_lolen]', final.ml_M), ('ML S2 [S_S2,is_lolen]', final.ml_S2),
                      ('ML S1 [S_S1,is_lolen]', final.ml_S1)]:
        print(f"   {nom:32s} pesos (c1; c2)={np.round(capa.weight.detach().numpy(), 3).tolist()} "
              f"sesgos={np.round(capa.bias.detach().numpy(), 3).tolist()}")

    out = df.copy()
    out['R_baseline'], out['R_fisica'], out['R_hibrido_anidado'] = pred_base, pred_fis, pred_nest
    for n in nombres:
        out[f'R_{n}'] = pred_cfg[n]
    out.to_csv(ARCHIVO_RES, index=False, sep=';', decimal=',')

    print(f"Guardado: {ARCHIVO_RES}")
    graficar(df, todo, base, final, pred_base, pred_fis, pred_nest, cfg_final)
