import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
import matplotlib.ticker as mticker
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from adjustText import adjust_text
# 0. Carga de datos
campo = pd.read_csv(r'./DF_CAMPO.txt', sep=',')
labo = pd.read_csv('./DF_LABO.txt')  

F=['N','P','L','SG']

# 1. R vs alfa
fig, ax1 = plt.subplots()
ax1.set_xlabel(r'$\alpha$ [°]')
ax1.locator_params(axis='x', nbins=10)
ax1.locator_params(axis='y', nbins=8)
ax1.set_ylabel('R')
ax1.scatter(campo[(campo['formacion']=='N') & (campo['ubicación']=='F')]['alfa'],campo[(campo['formacion']=='N') & (campo['ubicación']=='F')]['R'], label='Formación Napostá',color='blue',alpha=1)
ax1.scatter(campo[(campo['formacion']=='P') & (campo['ubicación']=='F')]['alfa'],campo[(campo['formacion']=='P') & (campo['ubicación']=='F')]['R'], label='Formación Providencia',color='red',alpha=1)
ax1.scatter(campo[(campo['formacion']=='L') & (campo['ubicación']=='F')]['alfa'],campo[(campo['formacion']=='L') & (campo['ubicación']=='F')]['R'], label='Formación Lolén',color='green',alpha=1)
ax1.scatter(campo[(campo['formacion']=='SG') & (campo['ubicación']=='F')]['alfa'],campo[(campo['formacion']=='SG') & (campo['ubicación']=='F')]['R'], label='Formación Sauce Grande',color='black',alpha=1)
ax1.scatter(campo[(campo['formacion']=='N') & (campo['ubicación']=='CH')]['alfa'],campo[(campo['formacion']=='N') & (campo['ubicación']=='CH')]['R'], color='blue',marker='x')
ax1.scatter(campo[(campo['formacion']=='P') & (campo['ubicación']=='CH')]['alfa'],campo[(campo['formacion']=='P') & (campo['ubicación']=='CH')]['R'],color='red',marker='x')
ax1.scatter(campo[(campo['formacion']=='L') & (campo['ubicación']=='CH')]['alfa'],campo[(campo['formacion']=='L') & (campo['ubicación']=='CH')]['R'],color='green',marker='x')
ax1.scatter(campo[(campo['formacion']=='SG') & (campo['ubicación']=='CH')]['alfa'],campo[(campo['formacion']=='SG') & (campo['ubicación']=='CH')]['R'],color='black',marker='x')
ax1.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False)
plt.savefig('campo_Ralfa.png', dpi=300, bbox_inches='tight')
plt.show()

# 2. R medio para alfa = 0° y 90°
n0f=campo[(campo['formacion'] == 'N') & (campo['ubicación'] == 'F') & (campo['alfa']==0)]['R'].mean()
n90f =campo[(campo['formacion'] == 'N') & (campo['ubicación'] == 'F') & (campo['alfa']==90)]['R'].mean()
p0f=campo[(campo['formacion'] == 'P') & (campo['ubicación'] == 'F') & (campo['alfa']==0)]['R'].mean()
p90f =campo[(campo['formacion'] == 'P') & (campo['ubicación'] == 'F') & (campo['alfa']==90)]['R'].mean()
l0f=campo[(campo['formacion'] == 'L') & (campo['ubicación'] == 'F') & (campo['alfa']==0)]['R'].mean()
l90f =campo[(campo['formacion'] == 'L') & (campo['ubicación'] == 'F') & (campo['alfa']==90)]['R'].mean()
sg0f=campo[(campo['formacion'] == 'SG') & (campo['ubicación'] == 'F') & (campo['alfa']==0)]['R'].mean()
sg90f =campo[(campo['formacion'] == 'SG') & (campo['ubicación'] == 'F') & (campo['alfa']==90)]['R'].mean()

n0c=campo[(campo['formacion'] == 'N') & (campo['ubicación'] == 'CH') & (campo['alfa']==0)]['R'].mean()
n90c =campo[(campo['formacion'] == 'N') & (campo['ubicación'] == 'CH') & (campo['alfa']==90)]['R'].mean()
p0c=campo[(campo['formacion'] == 'P') & (campo['ubicación'] == 'CH') & (campo['alfa']==0)]['R'].mean()
p90c =campo[(campo['formacion'] == 'P') & (campo['ubicación'] == 'CH') & (campo['alfa']==90)]['R'].mean()
l0c=campo[(campo['formacion'] == 'L') & (campo['ubicación'] == 'CH') & (campo['alfa']==0)]['R'].mean()
l90c =campo[(campo['formacion'] == 'L') & (campo['ubicación'] == 'CH') & (campo['alfa']==90)]['R'].mean()
sg0c=campo[(campo['formacion'] == 'SG') & (campo['ubicación'] == 'CH') & (campo['alfa']==0)]['R'].mean()
sg90c =campo[(campo['formacion'] == 'SG') & (campo['ubicación'] == 'CH') & (campo['alfa']==90)]['R'].mean()

d090 = pd.DataFrame({
    'formacion': ['N', 'P', 'L', 'SG','N', 'P', 'L', 'SG','N', 'P', 'L', 'SG','N', 'P', 'L', 'SG'],
    'ubicacion': ['F', 'F', 'F', 'F','F', 'F', 'F', 'F','CH', 'CH', 'CH', 'CH','CH', 'CH', 'CH', 'CH'],
    'alfa': [0,0,0,0,90,90,90,90,0,0,0,0,90,90,90,90],
    'R': [n0f,p0f,l0f,sg0f,n90f,p90f,l90f,sg90f,n0c,p0c,l0c,sg0c,n90c,p90c,l90c,sg90c]
 })      

formacion_nombres = {'N': 'Formación Napostá', 'P': 'Formación Providencia', 'L': 'Formación Lolén', 'SG': 'Formación Sauce Grande'}
colores_formacion = {'Formación Napostá': 'blue', 'Formación Providencia': 'red', 'Formación Lolén': 'green', 'Formación Sauce Grande': 'black'}
d090['alfa_compacto'] = d090['alfa'].map({0: 0, 90: 1})

fig, ax = plt.subplots(figsize=(5, 4))
for formacion in d090['formacion'].unique():
    for ubicacion in d090['ubicacion'].unique():
        subdf = d090[(d090['formacion'] == formacion) & (d090['ubicacion'] == ubicacion)]
        ax.scatter(subdf['alfa_compacto'], subdf['R'], color=colores_formacion[formacion_nombres[formacion]],alpha=1, 
                   marker='o' if ubicacion == 'F' else 'x', label=formacion_nombres[formacion] if ubicacion == 'F' else None)

ax.set_xticks([0, 1]); ax.set_xticklabels(['0', '90']); ax.set_xlim(-0.3, 1.3)
ax.set_xlabel(r'$\alpha$ [°]'); ax.set_ylabel('R')
desplazamiento_x = {'N': 0.05, 'P': 0.15, 'L': 0.25, 'SG': 0.35}

for _, row in d090.iterrows():
    if pd.notnull(row['R']):
        dx = 0.05 if row['ubicacion'] == 'F' else -0.05
        alineacion = 'left' if row['ubicacion'] == 'F' else 'right'
        
        ax.text(row['alfa_compacto'] + dx, row['R'], f'{row["R"]:.1f}', 
                fontsize=9, va='center', ha=alineacion)

ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False)
plt.savefig('campo_Rchf.png', dpi=300, bbox_inches='tight')
plt.show()


# 3. R vs beta

fig, ax1 = plt.subplots()
ax1.set_xlabel(r'$\beta$ [°]')
ax1.set_ylabel('R')
ax1.scatter(campo[(campo['formacion']=='N') & (campo['ubicación']=='F')]['beta'],campo[(campo['formacion']=='N') & (campo['ubicación']=='F')]['R'], label='Formación Napostá',color='blue',alpha=1)
ax1.scatter(campo[(campo['formacion']=='P') & (campo['ubicación']=='F')]['beta'],campo[(campo['formacion']=='P') & (campo['ubicación']=='F')]['R'], label='Formación Providencia',color='red',alpha=1)
ax1.scatter(campo[(campo['formacion']=='L') & (campo['ubicación']=='F')]['beta'],campo[(campo['formacion']=='L') & (campo['ubicación']=='F')]['R'], label='Formación Lolén',color='green',alpha=1)
ax1.scatter(campo[(campo['formacion']=='SG') & (campo['ubicación']=='F')]['beta'],campo[(campo['formacion']=='SG') & (campo['ubicación']=='F')]['R'], label='Formación Sauce Grande',color='black',alpha=1)
ax1.scatter(campo[(campo['formacion']=='N') & (campo['ubicación']=='CH')]['beta'],campo[(campo['formacion']=='N') & (campo['ubicación']=='CH')]['R'], color='blue',marker='x')
ax1.scatter(campo[(campo['formacion']=='P') & (campo['ubicación']=='CH')]['beta'],campo[(campo['formacion']=='P') & (campo['ubicación']=='CH')]['R'],color='red',marker='x')
ax1.scatter(campo[(campo['formacion']=='L') & (campo['ubicación']=='CH')]['beta'],campo[(campo['formacion']=='L') & (campo['ubicación']=='CH')]['R'],color='green',marker='x')
ax1.scatter(campo[(campo['formacion']=='SG') & (campo['ubicación']=='CH')]['beta'],campo[(campo['formacion']=='SG') & (campo['ubicación']=='CH')]['R'],color='black',marker='x')
ax1.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False)
plt.savefig('campo_Rbeta.png', dpi=300, bbox_inches='tight')
plt.show()

# 4. Gráfico polar de R vs alfa

fig = plt.figure(figsize=(7,7))
ax_pol = fig.add_subplot(111, projection='polar')

colores_f = {'N':'blue', 'P':'red', 'L':'green', 'SG':'black'}
formacion_nombres = {
    'N': 'Formación Napostá', 
    'P': 'Formación Providencia', 
    'L': 'Formación Lolén', 
    'SG': 'Formación Sauce Grande'
}

for f in F:
    d = campo[campo['formacion']==f]
    if not d.empty:
        ax_pol.scatter(np.deg2rad(d['alfa']), d['R'], 
                       color=colores_f[f], 
                       alpha=1, 
                       label=formacion_nombres[f])

ax_pol.set_thetamin(0)
ax_pol.set_thetamax(90)
ax_pol.set_theta_zero_location('N')
ax_pol.set_theta_direction(-1)

r_max = ax_pol.get_rmax()
ax_pol.text(np.deg2rad(55), r_max * 1.1, r'$\alpha$ [°]', 
            ha='center', va='center', fontsize=12)
ax_pol.set_ylabel('R', labelpad=20, fontsize=12)
ax_pol.legend(loc='upper right', bbox_to_anchor=(1.3, 1), frameon=False)
plt.savefig('campo_polar.png', dpi=300, bbox_inches='tight')
plt.show()
        

# 5. Boxplots por intervalos de alfa

bins_bordes = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90]
labels_limpios = [f"{bins_bordes[i]}-{bins_bordes[i+1]}" for i in range(len(bins_bordes)-1)]
campo['alfa_bins'] = pd.cut(campo['alfa'], bins=bins_bordes, labels=labels_limpios, include_lowest=True)

sns.set_style("whitegrid", {'grid.linestyle': '--', 'grid.alpha': 0.5})
sns.set_context("notebook", font_scale=1.1)

colores_con_alpha = {k: to_rgba(v, alpha=1) for k, v in colores_f.items()}

plt.figure(figsize=(12, 7))
orden = ['N', 'P', 'L', 'SG']

ax = sns.boxplot(data=campo, x='alfa_bins', y='R', hue='formacion',
                 palette=colores_con_alpha, hue_order=orden,
                 showfliers=True, linewidth=1.5)

# Medias por intervalo
medias = campo.groupby(['alfa_bins', 'formacion'], observed=False)['R'].mean().reset_index()
mapa_x = {label: i for i, label in enumerate(labels_limpios)}
medias['x_num'] = medias['alfa_bins'].map(mapa_x)

for f in orden:
    datos_f = medias[medias['formacion'] == f].dropna().sort_values('x_num')
    
    plt.plot(datos_f['x_num'], datos_f['R'],
             color=colores_f[f],
             marker='o', markersize=6,
             linestyle='-', linewidth=2.5,
             alpha=0.9,
             label='_nolegend_')

elementos_leyenda = [
    Line2D([0], [0], color=colores_f[f], lw=0, marker='s', markersize=10, 
           markerfacecolor=to_rgba(colores_f[f], alpha=1),
           label=formacion_nombres[f])
    for f in orden
]

plt.legend(handles=elementos_leyenda, bbox_to_anchor=(1.02, 1), loc='upper left', frameon=False)

plt.ylabel("R (Índice de Rebote)")
plt.xlabel(r'Rango de $\alpha$ [°]')

sns.despine(trim=True)
plt.tight_layout()
plt.savefig('campo_box.png', dpi=300, bbox_inches='tight')
plt.show()
