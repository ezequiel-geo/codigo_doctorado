import io
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Datos de TC (20 muestras)
data_tc = """Muestra;Formacion;n;AR0;FF1;AW;N0;N1;FF0;AR1;AF1;TC
P1C;Napostá;1469;1.40;0.75;0.71;1269;200;0.81;3.02;0.91;1.01
P2C;Napostá;2463;1.41;1.15;0.71;2180;283;0.82;2.99;0.93;1.00
P3C;Napostá;1444;1.45;0.70;0.58;1228;216;0.76;2.65;0.79;0.84
P4C;Napostá;460;1.44;0.49;0.79;392;68;0.68;2.57;0.98;1.28
P5C;Lolén;1459;1.41;0.59;0.53;1278;181;0.77;2.65;0.89;0.76
P6C;Lolén;1005;1.45;0.51;0.52;836;169;0.67;2.68;0.80;0.84
P7C;Sauce Grande;1074;1.39;0.48;0.50;965;109;0.74;2.48;0.96;0.72
P14C;Providencia;993;1.43;0.54;0.50;860;133;0.74;2.92;0.87;0.75
P16C;Providencia;766;1.45;0.52;0.49;660;106;0.69;2.60;0.78;0.75
P17C;Providencia;610;1.47;0.49;0.64;470;140;0.65;2.84;0.78;1.09
P20C;Providencia;1215;1.42;0.65;0.66;1005;210;0.75;2.80;0.84;1.00
P23C;Lolén;1828;1.41;1.18;0.50;1634;194;0.72;2.66;0.90;0.74
P24C;Lolén;2149;1.43;0.63;0.50;1832;317;0.76;2.59;0.66;0.69
P26C;Lolén;2111;1.41;0.70;0.52;1845;266;0.78;2.63;0.87;0.73
P28C;Lolén;997;1.43;0.57;0.44;864;133;0.72;2.64;0.82;0.65
P30C;Sauce Grande;1154;1.37;0.53;0.43;1065;89;0.78;2.47;0.75;0.57
P32C;Sauce Grande;833;1.41;0.55;0.40;739;94;0.76;2.48;0.89;0.57
P33C;Sauce Grande;931;1.37;0.59;0.41;870;61;0.80;2.39;0.91;0.53
P38C;Napostá;1595;1.40;0.70;0.68;1409;186;0.80;2.73;0.88;0.94
P39C;Napostá;881;1.41;0.51;0.69;745;136;0.73;2.62;0.94;1.06"""

df = pd.read_csv(io.StringIO(data_tc), sep=';')

# 2. Cálculo de proporción de granos elongados (N1/n)
df['N1/n'] = df['N1'] / df['n']

# 3. Matriz de correlación
cols_analisis = ['AW', 'N1/n', 'AR1', 'AR0', 'AF1', 'FF1', 'FF0', 'N1', 'N0', 'TC']
matriz_corr = df[cols_analisis].corr(method='spearman')

# 4. Resultados
print("=== MATRIZ DE CORRELACIÓN COMPLETA ===")
print(matriz_corr.round(4).to_string())

print("\n=== CORRELACIÓN DE SPEARMAN ORDENADA FRENTE A TC ===")
print(matriz_corr['TC'].sort_values(ascending=False).to_frame(name='r_Spearman').round(4))

# 5. Mapa de calor
plt.figure(figsize=(8, 6.5))
sns.heatmap(
    matriz_corr,
    annot=True,
    fmt=".3f",
    cmap="vlag",
    center=0,
    vmin=-1,
    vmax=1,
    linewidths=0.5,
   cbar_kws={'label': r'Coeficiente de correlación de Spearman ($\rho$)'}
)
plt.xticks(rotation=45, ha='right', fontsize=9.5)
plt.yticks(rotation=0, fontsize=9.5)
plt.tight_layout()
plt.show()
