import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# 1. Carga de datos
df = pd.read_csv('parametros_completos.txt', sep=',', decimal='.', encoding='utf-8-sig')

# 2. Parámetros

columnas_elegidas = [
    'e_s',
    'theta', 
    'S_S1', 
    'S_S2', 
    'd_total',
    'S_total',
    'kappa_total',
    'TC', 
    'pct_recristalizacion', 
    'D_total'
]

df_filtrado = df[columnas_elegidas]

# 3. Matriz de correlación (Spearman)
matriz_spearman = df_filtrado.corr(method='spearman')

nuevos_nombres = [
    r'$\bar{e}_s$',
    r'$\theta$',
    r'$S_{S_1}$',
    r'$S_{S_2}$',
    r'$d[\mu m]$',
    r'$S$',
    r'$\kappa$',
    'TC',
    '% recristalización',
    'D'
]

# 4. Mapa de calor
plt.figure(figsize=(12, 10))

sns.heatmap(
    matriz_spearman, 
    annot=True,          
    fmt=".2f",           
    cmap='coolwarm',     
    center=0,            
    vmin=-1, 
    vmax=1,
    square=True,
    linewidths=0.5,
    cbar_kws={'label': 'Coeficiente de correlación de Spearman (\u03c1)', "shrink": .8},
    xticklabels=nuevos_nombres,
    yticklabels=nuevos_nombres
)

plt.xticks(rotation=45, ha='right', fontsize=10)
plt.yticks(rotation=0, fontsize=10)
plt.tight_layout()

plt.show()
