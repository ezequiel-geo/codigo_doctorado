import numpy as np
import mplstereonet
import matplotlib.pyplot as plt
import pandas as pd
import matplotlib.lines as mlines

# 0. Parámetros visuales
SIZE_PUNTOS = 14
SIZE_LEYENDA_SIMBOLO = 10
SIZE_FUENTE_TEXTO = 12
OPACIDAD = 1.0
GROSOR_BORDE = 1.0
GROSOR_CRUZ = 1.5
LINEWIDTH_LEYENDA = 2

df = pd.read_excel('ESTRUCT_DF.xlsx')
df_limpio = df.dropna(subset=['L_az', 'L_buz'])

# 1. Estereograma general: S0, S1, S2 y L2
fig = plt.figure(figsize=(8,10))
ax = fig.add_subplot(111, projection='stereonet')

# Estratificación S0
ax.pole(df[df["formacion"] == "Napostá"]["S0_az"].to_numpy(copy=True), df[df["formacion"] == "Napostá"]["S0_incl"].to_numpy(copy=True), c='b', marker="s", markersize=SIZE_PUNTOS, alpha=OPACIDAD, markeredgecolor='black', markeredgewidth=GROSOR_BORDE)
ax.pole(df[df["formacion"] == "Providencia"]["S0_az"].to_numpy(copy=True), df[df["formacion"] == "Providencia"]["S0_incl"].to_numpy(copy=True), c='r', marker="s", markersize=SIZE_PUNTOS, alpha=OPACIDAD, markeredgecolor='black', markeredgewidth=GROSOR_BORDE)
ax.pole(df[df["formacion"] == "Lolén"]["S0_az"].to_numpy(copy=True), df[df["formacion"] == "Lolén"]["S0_incl"].to_numpy(copy=True), c='g', marker="s", markersize=SIZE_PUNTOS, alpha=OPACIDAD, markeredgecolor='black', markeredgewidth=GROSOR_BORDE)
ax.pole(df[df["formacion"] == "Sauce Grande"]["S0_az"].to_numpy(copy=True), df[df["formacion"] == "Sauce Grande"]["S0_incl"].to_numpy(copy=True), c='black', marker="s", markersize=SIZE_PUNTOS, alpha=OPACIDAD, markeredgecolor='black', markeredgewidth=GROSOR_BORDE)

# Foliación S2 (columnas F1 de la planilla)
ax.pole(df[df["formacion"] == "Napostá"]["F1_az"].to_numpy(copy=True), df[df["formacion"] == "Napostá"]["F1_incl"].to_numpy(copy=True), c='b', markersize=SIZE_PUNTOS, alpha=OPACIDAD, markeredgecolor='black', markeredgewidth=GROSOR_BORDE)
ax.pole(df[df["formacion"] == "Providencia"]["F1_az"].to_numpy(copy=True), df[df["formacion"] == "Providencia"]["F1_incl"].to_numpy(copy=True), c='r', markersize=SIZE_PUNTOS, alpha=OPACIDAD, markeredgecolor='black', markeredgewidth=GROSOR_BORDE)
ax.pole(df[df["formacion"] == "Lolén"]["F1_az"].to_numpy(copy=True), df[df["formacion"] == "Lolén"]["F1_incl"].to_numpy(copy=True), c='g', markersize=SIZE_PUNTOS, alpha=OPACIDAD, markeredgecolor='black', markeredgewidth=GROSOR_BORDE)
ax.pole(df[df["formacion"] == "Sauce Grande"]["F1_az"].to_numpy(copy=True), df[df["formacion"] == "Sauce Grande"]["F1_incl"].to_numpy(copy=True), c='black', markersize=SIZE_PUNTOS, alpha=OPACIDAD, markeredgecolor='black', markeredgewidth=GROSOR_BORDE)

# Foliación S1 (columnas F2 de la planilla)
ax.pole(df[df["formacion"] == "Napostá"]["F2_az"].to_numpy(copy=True), df[df["formacion"] == "Napostá"]["F2_incl"].to_numpy(copy=True), c='b', marker="v", markersize=SIZE_PUNTOS, alpha=OPACIDAD, markeredgecolor='black', markeredgewidth=GROSOR_BORDE)
ax.pole(df[df["formacion"] == "Providencia"]["F2_az"].to_numpy(copy=True), df[df["formacion"] == "Providencia"]["F2_incl"].to_numpy(copy=True), c='r', marker="v", markersize=SIZE_PUNTOS, alpha=OPACIDAD, markeredgecolor='black', markeredgewidth=GROSOR_BORDE)
ax.pole(df[df["formacion"] == "Lolén"]["F2_az"].to_numpy(copy=True), df[df["formacion"] == "Lolén"]["F2_incl"].to_numpy(copy=True), c='g', marker="v", markersize=SIZE_PUNTOS, alpha=OPACIDAD, markeredgecolor='black', markeredgewidth=GROSOR_BORDE)
ax.pole(df[df["formacion"] == "Sauce Grande"]["F2_az"].to_numpy(copy=True), df[df["formacion"] == "Sauce Grande"]["F2_incl"].to_numpy(copy=True), c='black', marker="v", markersize=SIZE_PUNTOS, alpha=OPACIDAD, markeredgecolor='black', markeredgewidth=GROSOR_BORDE)

# Lineación L2
ax.line(df_limpio[df_limpio["formacion"] == "Napostá"]["L_buz"].to_numpy(copy=True), df_limpio[df_limpio["formacion"] == "Napostá"]["L_az"].to_numpy(copy=True), c='b', marker="x", markersize=SIZE_PUNTOS, alpha=OPACIDAD, markeredgewidth=GROSOR_CRUZ)
ax.line(df_limpio[df_limpio["formacion"] == "Providencia"]["L_buz"].to_numpy(copy=True), df_limpio[df_limpio["formacion"] == "Providencia"]["L_az"].to_numpy(copy=True), c='r', marker="x", markersize=SIZE_PUNTOS, alpha=OPACIDAD, markeredgewidth=GROSOR_CRUZ)
ax.line(df_limpio[df_limpio["formacion"] == "Lolén"]["L_buz"].to_numpy(copy=True), df_limpio[df_limpio["formacion"] == "Lolén"]["L_az"].to_numpy(copy=True), c='g', marker="x", markersize=SIZE_PUNTOS, alpha=OPACIDAD, markeredgewidth=GROSOR_CRUZ)
ax.line(df_limpio[df_limpio["formacion"] == "Sauce Grande"]["L_buz"].to_numpy(copy=True), df_limpio[df_limpio["formacion"] == "Sauce Grande"]["L_az"].to_numpy(copy=True), c='black', marker="x", markersize=SIZE_PUNTOS, alpha=OPACIDAD, markeredgewidth=GROSOR_CRUZ)

def contar(fm, col, df_ref):
    return df_ref[(df_ref["formacion"] == fm) & (df_ref[col].notna())].shape[0]

color_handles = [
    mlines.Line2D([], [], color='b', linestyle='-', linewidth=LINEWIDTH_LEYENDA, label=fr'Napostá ($n_{{S_0}}$={contar("Napostá", "S0_az", df)}, $n_{{S_1}}$={contar("Napostá", "F2_az", df)}, $n_{{S_2}}$={contar("Napostá", "F1_az", df)}, $n_{{L_2}}$={contar("Napostá", "L_az", df_limpio)})'),
    mlines.Line2D([], [], color='r', linestyle='-', linewidth=LINEWIDTH_LEYENDA, label=fr'Providencia ($n_{{S_0}}$={contar("Providencia", "S0_az", df)}, $n_{{S_1}}$={contar("Providencia", "F2_az", df)}, $n_{{S_2}}$={contar("Providencia", "F1_az", df)}, $n_{{L_2}}$={contar("Providencia", "L_az", df_limpio)})'),
    mlines.Line2D([], [], color='g', linestyle='-', linewidth=LINEWIDTH_LEYENDA, label=fr'Lolén ($n_{{S_0}}$={contar("Lolén", "S0_az", df)}, $n_{{S_1}}$={contar("Lolén", "F2_az", df)}, $n_{{S_2}}$={contar("Lolén", "F1_az", df)}, $n_{{L_2}}$={contar("Lolén", "L_az", df_limpio)})'),
    mlines.Line2D([], [], color='black', linestyle='-', linewidth=LINEWIDTH_LEYENDA, label=fr'Sauce Grande ($n_{{S_0}}$={contar("Sauce Grande", "S0_az", df)}, $n_{{S_1}}$={contar("Sauce Grande", "F2_az", df)}, $n_{{S_2}}$={contar("Sauce Grande", "F1_az", df)}, $n_{{L_2}}$={contar("Sauce Grande", "L_az", df_limpio)})'),
]

legend1 = ax.legend(handles=color_handles, loc='upper left', bbox_to_anchor=(0, -0.1), frameon=False, fontsize=SIZE_FUENTE_TEXTO) 
ax.add_artist(legend1)

marker_handles = [
    mlines.Line2D([], [], color='black', marker='s', linestyle='None', markersize=SIZE_LEYENDA_SIMBOLO, label='Estratificación $S_0$', markeredgecolor='black', markeredgewidth=GROSOR_BORDE),
    mlines.Line2D([], [], color='black', marker='v', linestyle='None', markersize=SIZE_LEYENDA_SIMBOLO, label='Foliación $S_1$', markeredgecolor='black', markeredgewidth=GROSOR_BORDE),
    mlines.Line2D([], [], color='black', marker='o', linestyle='None', markersize=SIZE_LEYENDA_SIMBOLO, label='Foliación $S_2$', markeredgecolor='black', markeredgewidth=GROSOR_BORDE),
    mlines.Line2D([], [], color='black', marker='x', linestyle='None', markersize=SIZE_LEYENDA_SIMBOLO, label='Lineación $L_2$', markeredgewidth=GROSOR_CRUZ)
]

legend2 = ax.legend(handles=marker_handles, loc='upper left', bbox_to_anchor=(0, -0.3), frameon=False, fontsize=SIZE_FUENTE_TEXTO) 

for spine in ax.spines.values():
    spine.set_linewidth(2)
ax.tick_params(width=2, labelsize=10)
ax.grid(False)
plt.show()

# 2. Formación Napostá
fig = plt.figure(figsize=(8,8))
ax = fig.add_subplot(111, projection='stereonet')

ax.pole(df[df["formacion"] == "Napostá"]["S0_az"].to_numpy(copy=True), df[df["formacion"] == "Napostá"]["S0_incl"].to_numpy(copy=True), c='b', marker="s", markersize=SIZE_PUNTOS, alpha=OPACIDAD, markeredgecolor='black', markeredgewidth=GROSOR_BORDE)
ax.pole(df[df["formacion"] == "Napostá"]["F1_az"].to_numpy(copy=True), df[df["formacion"] == "Napostá"]["F1_incl"].to_numpy(copy=True), c='b', markersize=SIZE_PUNTOS, alpha=OPACIDAD, markeredgecolor='black', markeredgewidth=GROSOR_BORDE)
ax.pole(df[df["formacion"] == "Napostá"]["F2_az"].to_numpy(copy=True), df[df["formacion"] == "Napostá"]["F2_incl"].to_numpy(copy=True), c='b', marker="v", markersize=SIZE_PUNTOS, alpha=OPACIDAD, markeredgecolor='black', markeredgewidth=GROSOR_BORDE)
ax.line(df_limpio[df_limpio["formacion"] == "Napostá"]["L_buz"].to_numpy(copy=True), df_limpio[df_limpio["formacion"] == "Napostá"]["L_az"].to_numpy(copy=True), c='b', marker="x", markersize=SIZE_PUNTOS, alpha=OPACIDAD, markeredgewidth=GROSOR_CRUZ)

square_marker = mlines.Line2D([], [], color='b', marker='s', markersize=SIZE_LEYENDA_SIMBOLO, label='Estratificación $S_0$', linestyle='None', markeredgecolor='black', markeredgewidth=GROSOR_BORDE)
triangle_marker = mlines.Line2D([], [], color='b', marker='v', markersize=SIZE_LEYENDA_SIMBOLO, label='Foliación $S_1$', linestyle='None', markeredgecolor='black', markeredgewidth=GROSOR_BORDE)
circle_marker = mlines.Line2D([], [], color='b', marker='o', markersize=SIZE_LEYENDA_SIMBOLO, label='Foliación $S_2$', linestyle='None', markeredgecolor='black', markeredgewidth=GROSOR_BORDE)
cross_marker = mlines.Line2D([], [], color='b', marker='x', markersize=SIZE_LEYENDA_SIMBOLO, label='Lineación $L_2$', linestyle='None', markeredgewidth=GROSOR_CRUZ)

ax.legend(handles=[square_marker, triangle_marker, circle_marker, cross_marker], loc='upper left', bbox_to_anchor=(1.02, 1), fontsize=SIZE_FUENTE_TEXTO, frameon=True, framealpha=1, edgecolor='black', borderpad=0.8, handletextpad=0.5)
for spine in ax.spines.values():
    spine.set_linewidth(2)
ax.tick_params(width=2, labelsize=10)
ax.grid(False)
plt.show()

# 3. Formación Providencia
fig = plt.figure(figsize=(8,8))
ax = fig.add_subplot(111, projection='stereonet')

ax.pole(df[df["formacion"] == "Providencia"]["S0_az"].to_numpy(copy=True), df[df["formacion"] == "Providencia"]["S0_incl"].to_numpy(copy=True), c='r', marker="s", markersize=SIZE_PUNTOS, alpha=OPACIDAD, markeredgecolor='black', markeredgewidth=GROSOR_BORDE)
ax.pole(df[df["formacion"] == "Providencia"]["F1_az"].to_numpy(copy=True), df[df["formacion"] == "Providencia"]["F1_incl"].to_numpy(copy=True), c='r', markersize=SIZE_PUNTOS, alpha=OPACIDAD, markeredgecolor='black', markeredgewidth=GROSOR_BORDE)
ax.pole(df[df["formacion"] == "Providencia"]["F2_az"].to_numpy(copy=True), df[df["formacion"] == "Providencia"]["F2_incl"].to_numpy(copy=True), c='r', marker="v", markersize=SIZE_PUNTOS, alpha=OPACIDAD, markeredgecolor='black', markeredgewidth=GROSOR_BORDE)
ax.line(df_limpio[df_limpio["formacion"] == "Providencia"]["L_buz"].to_numpy(copy=True), df_limpio[df_limpio["formacion"] == "Providencia"]["L_az"].to_numpy(copy=True), c='r', marker="x", markersize=SIZE_PUNTOS, alpha=OPACIDAD, markeredgewidth=GROSOR_CRUZ)

square_marker = mlines.Line2D([], [], color='r', marker='s', markersize=SIZE_LEYENDA_SIMBOLO, label='Estratificación $S_0$', linestyle='None', markeredgecolor='black', markeredgewidth=GROSOR_BORDE)
triangle_marker = mlines.Line2D([], [], color='r', marker='v', markersize=SIZE_LEYENDA_SIMBOLO, label='Foliación $S_1$', linestyle='None', markeredgecolor='black', markeredgewidth=GROSOR_BORDE)
circle_marker = mlines.Line2D([], [], color='r', marker='o', markersize=SIZE_LEYENDA_SIMBOLO, label='Foliación $S_2$', linestyle='None', markeredgecolor='black', markeredgewidth=GROSOR_BORDE)
cross_marker = mlines.Line2D([], [], color='r', marker='x', markersize=SIZE_LEYENDA_SIMBOLO, label='Lineación $L_2$', linestyle='None', markeredgewidth=GROSOR_CRUZ)

ax.legend(handles=[square_marker, triangle_marker, circle_marker, cross_marker], loc='upper left', bbox_to_anchor=(1.02, 1), fontsize=SIZE_FUENTE_TEXTO, frameon=True, framealpha=1, edgecolor='black', borderpad=0.8, handletextpad=0.5)
for spine in ax.spines.values():
    spine.set_linewidth(2)
ax.tick_params(width=2, labelsize=10)
ax.grid(False)
plt.show()

# 4. Formación Lolén
fig = plt.figure(figsize=(8,8))
ax = fig.add_subplot(111, projection='stereonet')

ax.pole(df[df["formacion"] == "Lolén"]["S0_az"].to_numpy(copy=True), df[df["formacion"] == "Lolén"]["S0_incl"].to_numpy(copy=True), c='g', marker="s", markersize=SIZE_PUNTOS, alpha=OPACIDAD, markeredgecolor='black', markeredgewidth=GROSOR_BORDE)
ax.pole(df[df["formacion"] == "Lolén"]["F1_az"].to_numpy(copy=True), df[df["formacion"] == "Lolén"]["F1_incl"].to_numpy(copy=True), c='g', markersize=SIZE_PUNTOS, alpha=OPACIDAD, markeredgecolor='black', markeredgewidth=GROSOR_BORDE)
ax.pole(df[df["formacion"] == "Lolén"]["F2_az"].to_numpy(copy=True), df[df["formacion"] == "Lolén"]["F2_incl"].to_numpy(copy=True), c='g', marker="v", markersize=SIZE_PUNTOS, alpha=OPACIDAD, markeredgecolor='black', markeredgewidth=GROSOR_BORDE)
ax.line(df_limpio[df_limpio["formacion"] == "Lolén"]["L_buz"].to_numpy(copy=True), df_limpio[df_limpio["formacion"] == "Lolén"]["L_az"].to_numpy(copy=True), c='g', marker="x", markersize=SIZE_PUNTOS, alpha=OPACIDAD, markeredgewidth=GROSOR_CRUZ)

square_marker = mlines.Line2D([], [], color='g', marker='s', markersize=SIZE_LEYENDA_SIMBOLO, label='Estratificación $S_0$', linestyle='None', markeredgecolor='black', markeredgewidth=GROSOR_BORDE)
triangle_marker = mlines.Line2D([], [], color='g', marker='v', markersize=SIZE_LEYENDA_SIMBOLO, label='Foliación $S_1$', linestyle='None', markeredgecolor='black', markeredgewidth=GROSOR_BORDE)
circle_marker = mlines.Line2D([], [], color='g', marker='o', markersize=SIZE_LEYENDA_SIMBOLO, label='Foliación $S_2$', linestyle='None', markeredgecolor='black', markeredgewidth=GROSOR_BORDE)
cross_marker = mlines.Line2D([], [], color='g', marker='x', markersize=SIZE_LEYENDA_SIMBOLO, label='Lineación $L_2$', linestyle='None', markeredgewidth=GROSOR_CRUZ)

ax.legend(handles=[square_marker, triangle_marker, circle_marker, cross_marker], loc='upper left', bbox_to_anchor=(1.02, 1), fontsize=SIZE_FUENTE_TEXTO, frameon=True, framealpha=1, edgecolor='black', borderpad=0.8, handletextpad=0.5)
for spine in ax.spines.values():
    spine.set_linewidth(2)
ax.tick_params(width=2, labelsize=10)
ax.grid(False)
plt.show()

# 5. Formación Sauce Grande
fig = plt.figure(figsize=(8,8))
ax = fig.add_subplot(111, projection='stereonet')

ax.pole(df[df["formacion"] == "Sauce Grande"]["S0_az"].to_numpy(copy=True), df[df["formacion"] == "Sauce Grande"]["S0_incl"].to_numpy(copy=True), c='black', marker="s", markersize=SIZE_PUNTOS, alpha=OPACIDAD, markeredgecolor='black', markeredgewidth=GROSOR_BORDE)
ax.pole(df[df["formacion"] == "Sauce Grande"]["F1_az"].to_numpy(copy=True), df[df["formacion"] == "Sauce Grande"]["F1_incl"].to_numpy(copy=True), c='black', markersize=SIZE_PUNTOS, alpha=OPACIDAD, markeredgecolor='black', markeredgewidth=GROSOR_BORDE)
ax.pole(df[df["formacion"] == "Sauce Grande"]["F2_az"].to_numpy(copy=True), df[df["formacion"] == "Sauce Grande"]["F2_incl"].to_numpy(copy=True), c='black', marker="v", markersize=SIZE_PUNTOS, alpha=OPACIDAD, markeredgecolor='black', markeredgewidth=GROSOR_BORDE)
ax.line(df_limpio[df_limpio["formacion"] == "Sauce Grande"]["L_buz"].to_numpy(copy=True), df_limpio[df_limpio["formacion"] == "Sauce Grande"]["L_az"].to_numpy(copy=True), c='black', marker="x", markersize=SIZE_PUNTOS, alpha=OPACIDAD, markeredgewidth=GROSOR_CRUZ)

square_marker = mlines.Line2D([], [], color='black', marker='s', markersize=SIZE_LEYENDA_SIMBOLO, label='Estratificación $S_0$', linestyle='None', markeredgecolor='black', markeredgewidth=GROSOR_BORDE)
triangle_marker = mlines.Line2D([], [], color='black', marker='v', markersize=SIZE_LEYENDA_SIMBOLO, label='Foliación $S_1$', linestyle='None', markeredgecolor='black', markeredgewidth=GROSOR_BORDE)
circle_marker = mlines.Line2D([], [], color='black', marker='o', markersize=SIZE_LEYENDA_SIMBOLO, label='Foliación $S_2$', linestyle='None', markeredgecolor='black', markeredgewidth=GROSOR_BORDE)
cross_marker = mlines.Line2D([], [], color='black', marker='x', markersize=SIZE_LEYENDA_SIMBOLO, label='Lineación $L_2$', linestyle='None', markeredgewidth=GROSOR_CRUZ)

ax.legend(handles=[square_marker, triangle_marker, circle_marker, cross_marker], loc='upper left', bbox_to_anchor=(1.02, 1), fontsize=SIZE_FUENTE_TEXTO, frameon=True, framealpha=1, edgecolor='black', borderpad=0.8, handletextpad=0.5)
for spine in ax.spines.values():
    spine.set_linewidth(2)
ax.tick_params(width=2, labelsize=10)
ax.grid(False)
plt.show()

# 6. Orientaciones medias
def calculate_mean_orientation(az, incl):
    valid = ~(np.isnan(az) | np.isnan(incl))
    az = az[valid]
    incl = incl[valid]
    if len(az) == 0:
        return np.nan, np.nan
    
    dip_dir = (az + 90) % 360
    trend_pole_rad = np.radians((az - 90) % 360)
    plunge_pole_rad = np.radians(90 - incl)
    
    x = np.sin(trend_pole_rad) * np.cos(plunge_pole_rad)
    y = np.cos(trend_pole_rad) * np.cos(plunge_pole_rad)
    z = np.sin(plunge_pole_rad)
    
    X, Y, Z = np.sum(x), np.sum(y), np.sum(z)
    R = np.sqrt(X**2 + Y**2 + Z**2)
    
    mean_trend_pole = np.degrees(np.arctan2(X, Y)) % 360
    mean_plunge_pole = np.degrees(np.arcsin(Z / R))
    
    mean_dip = 90 - mean_plunge_pole
    mean_azimuth = (mean_trend_pole + 90) % 360
    return mean_azimuth, mean_dip

def calculate_mean_lineation(az, buz):
    valid = ~(np.isnan(az) | np.isnan(buz))
    az = az[valid]
    buz = buz[valid]
    if len(az) == 0:
        return np.nan, np.nan
        
    trend_rad = np.radians(az)
    plunge_rad = np.radians(buz)
    
    x = np.sin(trend_rad) * np.cos(plunge_rad)
    y = np.cos(trend_rad) * np.cos(plunge_rad)
    z = np.sin(plunge_rad)
    
    X, Y, Z = np.sum(x), np.sum(y), np.sum(z)
    R = np.sqrt(X**2 + Y**2 + Z**2)
    
    mean_trend = np.degrees(np.arctan2(X, Y)) % 360
    mean_plunge = np.degrees(np.arcsin(Z / R))
    return mean_trend, mean_plunge


# 7. Estereogramas por formación y posición estructural (charnela o flanco)

SIZE_FUENTE_LEYENDA_SITIO = 24
SIZE_SIMBOLO_LEYENDA_SITIO = 18
SIZE_ROTULO_NORTE = 24
ROTULO_NORTE = 'N'

formaciones =[("Napostá", "b"), ("Providencia", "r"), ("Lolén", "g"), ("Sauce Grande", "black")]
sitios = {
    "Charnela": ["Charnela"],
    "Flanco": ["Limbo normal", "Limbo invertido"]
}

for fm, color in formaciones:
    for sitio_nombre, sitio_valores in sitios.items():
        
        mask_df = (df["formacion"] == fm) & (df["sitio_plegamiento"].isin(sitio_valores))
        df_filtrado = df[mask_df]
        
        mask_limpio = (df_limpio["formacion"] == fm) & (df_limpio["sitio_plegamiento"].isin(sitio_valores))
        df_limpio_filtrado = df_limpio[mask_limpio]
        
        n_f1 = df_filtrado["F1_az"].dropna().shape[0]
        n_f2 = df_filtrado["F2_az"].dropna().shape[0]
        n_l = df_limpio_filtrado["L_az"].dropna().shape[0]

        # Medias de S2 (F1), S1 (F2) y L2
        f1_az_mean, f1_incl_mean = calculate_mean_orientation(df_filtrado["F1_az"], df_filtrado["F1_incl"])
        f2_az_mean, f2_incl_mean = calculate_mean_orientation(df_filtrado["F2_az"], df_filtrado["F2_incl"])
        l_az_mean, l_buz_mean = calculate_mean_lineation(df_limpio_filtrado["L_az"], df_limpio_filtrado["L_buz"])
        
        lbl_s1 = f'$S_1$ {f2_az_mean:.0f}°/{f2_incl_mean:.0f}° (n={n_f2})' if n_f2 > 0 else f'$S_1$ (n=0)'
        lbl_s2 = f'$S_2$ {f1_az_mean:.0f}°/{f1_incl_mean:.0f}° (n={n_f1})' if n_f1 > 0 else f'$S_2$ (n=0)'
        lbl_l1 = f'$L_2$ {l_az_mean:.0f}°/{l_buz_mean:.0f}° (n={n_l})' if n_l > 0 else f'$L_2$ (n=0)'

        fig = plt.figure(figsize=(8,8))
        ax = fig.add_subplot(111, projection='stereonet')
        
        if n_f1 > 0:
            ax.pole(df_filtrado["F1_az"].to_numpy(copy=True), df_filtrado["F1_incl"].to_numpy(copy=True), 
                    c=color, markersize=SIZE_PUNTOS, alpha=OPACIDAD, markeredgecolor='black', markeredgewidth=GROSOR_BORDE)
        
        if n_f2 > 0:
            ax.pole(df_filtrado["F2_az"].to_numpy(copy=True), df_filtrado["F2_incl"].to_numpy(copy=True), 
                    c=color, marker="v", markersize=SIZE_PUNTOS, alpha=OPACIDAD, markeredgecolor='black', markeredgewidth=GROSOR_BORDE)
            
        if n_l > 0:
            ax.line(df_limpio_filtrado["L_buz"].to_numpy(copy=True), df_limpio_filtrado["L_az"].to_numpy(copy=True), 
                    c=color, marker="x", markersize=SIZE_PUNTOS, alpha=OPACIDAD, markeredgewidth=GROSOR_CRUZ)
            
        triangle_marker = mlines.Line2D([], [], color=color, marker='v', markersize=SIZE_SIMBOLO_LEYENDA_SITIO,
                                        label=lbl_s1, linestyle='None', markeredgecolor='black', markeredgewidth=GROSOR_BORDE)
        circle_marker = mlines.Line2D([], [], color=color, marker='o', markersize=SIZE_SIMBOLO_LEYENDA_SITIO,
                                      label=lbl_s2, linestyle='None', markeredgecolor='black', markeredgewidth=GROSOR_BORDE)
        cross_marker = mlines.Line2D([], [], color=color, marker='x', markersize=SIZE_SIMBOLO_LEYENDA_SITIO,
                                     label=lbl_l1, linestyle='None', markeredgewidth=GROSOR_CRUZ * 1.5)

        ax.legend(handles=[triangle_marker, circle_marker, cross_marker],
                  loc='upper left', bbox_to_anchor=(1.02, 1),
                  fontsize=SIZE_FUENTE_LEYENDA_SITIO, frameon=True, framealpha=1, edgecolor='black',
                  borderpad=0.8, handletextpad=0.5)

        for spine in ax.spines.values():
            spine.set_linewidth(2)
        ax.tick_params(width=2)
        ax.grid(False)

        ax.set_azimuth_ticks([0], labels=[ROTULO_NORTE], fontsize=SIZE_ROTULO_NORTE)
        
        plt.savefig(f"{fm}_{sitio_nombre}.png", dpi=600, bbox_inches='tight')
        plt.close()
