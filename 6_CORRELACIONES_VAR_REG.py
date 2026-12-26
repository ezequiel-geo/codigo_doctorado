import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# 1. Carga de datos
df = pd.read_csv('param_modelo.csv', sep=';', decimal=',', encoding='utf-8-sig')

if 'Unnamed: 13' in df.columns:
    df = df.drop(columns=['Unnamed: 13'])

# 2. Intervalos de alfa (10 grados)
df['orientacion'] = pd.cut(df['alfa'], bins=[-1, 10, 20, 30, 40, 50, 60, 70, 80, 91], 
                           labels=['0_10', '10_20', '20_30', '30_40', '40_50', '50_60', '60_70', '70_80', '80_90'])

# 3. Variables
target_col = 'R'
ignore_cols = ['estacion', 'muestra']
cont_cols = ['e_s', 'theta', 'TC', 'S_S2[mm]', 'S_S1[mm]', 'd[um]', 'S', 'alfa','D','AR','kappa']
cat_cols = ['formacion', 'pos_estr']

# 4. Imputación de valores faltantes (mediana por formación)
for col in cont_cols:
    if df[col].isnull().sum() > 0:
        df[col] = df.groupby('formacion')[col].transform(lambda x: x.fillna(x.median()))
        df[col] = df[col].fillna(df[col].median())

# 5. Variables dummy
df_modelo = df.drop(columns=ignore_cols)
df_encoded = pd.get_dummies(df_modelo, columns=cat_cols, drop_first=True)

# 6. Selección de variables
form_cols = [c for c in df_encoded.columns if c.startswith('formacion_')]
pos_cols = [c for c in df_encoded.columns if c.startswith('pos_estr_')]
orient_cols = [c for c in df_encoded.columns if c.startswith('orientacion_')]

cols_grado_1 = cont_cols

# 7. Matriz de correlación
df_corr = df_encoded[cols_grado_1].copy()
df_corr['R'] = df[target_col]

# Etiquetas de las variables
def renombrar_columnas(col):
    diccionario_basico = {
        'e_s': r'$\bar{e}_s$',
        'theta': r'$\theta$',
        'S_S2[mm]': r'$S_{S_2}$ [mm]',
        'S_S1[mm]': r'$S_{S_1}$ [mm]',
        'd[um]': r'$d$ [$\mu m$]',
        'TC': 'TC',
        'S': 'S',
        'R': 'R',
        'alfa':r'$\alpha$',
        'kappa':r'$\kappa$'
    }
    
    if col in diccionario_basico:
        return diccionario_basico[col]
    
    if col.startswith('formacion_'):
        f = col.split('_')[1]
        nombres = {'n': 'Napostá', 'p': 'Providencia', 'l': 'Lolén', 'sg': 'Sauce Grande'}
        return f"Formación {nombres.get(f, f.upper())}"
        
    if col.startswith('pos_estr_'):
        return col.replace('pos_estr_', 'Posición estructural ')
        
    if col.startswith('orientacion_'):
        rango = col.replace('orientacion_', '').split('_')
        if len(rango) == 2:
            return rf"$\alpha \in [{rango[0]}, {rango[1]})$"
            
    return col

df_corr.columns = [renombrar_columnas(c) for c in df_corr.columns]

corr_matrix = df_corr.corr(method="spearman")

# 8. Mapa de calor
plt.figure(figsize=(14, 12))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", vmin=-1, vmax=1, cbar_kws={'label': r'Coeficiente de correlación de Spearman ($\rho$)'})
plt.tight_layout()
plt.show()

print("=== Correlación de variables con R ===")
print(corr_matrix['R'].sort_values(ascending=False))
