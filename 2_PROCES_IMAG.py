import os
import glob
import time
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from skimage import measure
from skimage.segmentation import relabel_sequential
from skimage.io import imsave
from skimage.util import img_as_ubyte
from skimage.color import label2rgb
import torch
import warnings

warnings.filterwarnings('ignore')

from segment_anything import sam_model_registry, SamAutomaticMaskGenerator

# 0. Configuración: diámetro de corte [um] y escala [um/px] de cada microfotografía

CONFIG_FOTOS = {
    "P1C": {'cutoff': 85, 'scale': 5.2},
    "P2C": {'cutoff': 85, 'scale': 5.2},
    "P3C": {'cutoff': 85, 'scale': 5.2},
    "P4C": {'cutoff': 85, 'scale': 5.2},
    "P5C": {'cutoff': 60, 'scale': 5.2},
    "P6C": {'cutoff': 60, 'scale': 5.2},
    "P7C": {'cutoff': 45, 'scale': 5.2},
    "P14C": {'cutoff': 75, 'scale': 3.1},
    "P16C": {'cutoff': 75, 'scale': 3.1},
    "P17C": {'cutoff': 75, 'scale': 3.1},
    "P20C": {'cutoff': 75, 'scale': 3.1},
    "P23C": {'cutoff': 45, 'scale': 3.1},
    "P24C": {'cutoff': 45, 'scale': 3.1},
    "P26C": {'cutoff': 45, 'scale': 3.1},
    "P28C": {'cutoff': 50, 'scale': 3.1},
    "P30C": {'cutoff': 35, 'scale': 3.1},
    "P32C": {'cutoff': 35, 'scale': 3.1},
    "P33C": {'cutoff': 40, 'scale': 3.1},
    "P38C": {'cutoff': 85, 'scale': 3.1},
    "P39C": {'cutoff': 80, 'scale': 3.1},
}

FOTOS_SOLO_CLASTOS = ['P7C', 'P30C', 'P32C', 'P33C']
MIN_SIZE_MICRONS = 5.0
CUTOFF_BLG = 40.0

input_folder = "./FOTOS/"
output_folder = "./TEMPORAL/"

if not os.path.exists(output_folder):
    os.makedirs(output_folder)

# 1. Preprocesamiento (CLAHE sobre el canal L)
def realce_clahe_lab(image_bgr):
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l)
    lab_eq = cv2.merge((l_eq, a, b))
    return cv2.cvtColor(lab_eq, cv2.COLOR_LAB2RGB)

# 2. Estadística circular (SPO y kappa)
def estimar_kappa_von_mises(R_bar):
    if R_bar < 0.001: 
        return 0.0
    if R_bar >= 0.999: 
        return 99.99
    if R_bar < 0.53:
        k = 2 * R_bar + (R_bar ** 3) + (5 / 6) * (R_bar ** 5)
    elif R_bar < 0.85:
        k = -0.4 + 1.39 * R_bar + 0.43 / (1 - R_bar)
    else:
        k = 1 / (R_bar**3 - 4 * (R_bar**2) + 3 * R_bar)
    return round(float(k), 2)

def calcular_spo_axial(angulos_deg):
    if len(angulos_deg) == 0: 
        return 0.0, 0.0, 0.0
    ang_rad = np.deg2rad(angulos_deg * 2.0)
    C = np.mean(np.cos(ang_rad))
    S = np.mean(np.sin(ang_rad))
    R_bar = np.sqrt(C**2 + S**2)
    theta_mean_rad = 0.5 * np.arctan2(S, C)
    theta_mean_deg = np.rad2deg(theta_mean_rad) % 180
    kappa_val = estimar_kappa_von_mises(R_bar)
    return round(theta_mean_deg, 2), round(R_bar * 100, 2), kappa_val

def graficar_rosa_spo(angulos_deg, titulo, ruta_guardado):
    if len(angulos_deg) < 3: 
        return
    angulos_completos = np.concatenate([angulos_deg, (angulos_deg + 180) % 360])
    ang_rad = np.deg2rad(angulos_completos)
    num_bins = 36
    bins = np.linspace(0, 2 * np.pi, num_bins + 1)
    counts, _ = np.histogram(ang_rad, bins=bins)
    
    plt.figure(figsize=(5, 5))
    ax = plt.subplot(111, polar=True)
    width = (2 * np.pi) / num_bins
    ax.bar(bins[:-1], counts, width=width, align='edge', color='royalblue', edgecolor='black', alpha=0.75)
    ax.set_theta_zero_location('E')
    ax.set_theta_direction(1)
    ax.set_thetagrids(np.arange(0, 360, 45), labels=['0°/180°', '45°', '90°', '135°', '180°/0°', '225°', '270°', '315°'])
    plt.title(titulo, va='bottom', fontsize=9, fontweight='bold')
    plt.tight_layout()
    plt.savefig(ruta_guardado, dpi=300)
    plt.close('all')

# 3. Segmentación con SAM (ViT-L)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Iniciando SAM en: {device}")

if os.path.exists("./vit_l.pt"):
    CHECKPOINT_LOCAL = "./vit_l.pt"
elif os.path.exists("./sam_vit_l_0b3195.pth"):
    CHECKPOINT_LOCAL = "./sam_vit_l_0b3195.pth"
else:
    CHECKPOINT_LOCAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vit_l.pt")

sam = sam_model_registry["vit_l"](checkpoint=CHECKPOINT_LOCAL)
sam.to(device=device)

mask_generator = SamAutomaticMaskGenerator(
    model=sam,
    points_per_side=40,
    points_per_batch=64,
    pred_iou_thresh=0.48,
    stability_score_thresh=0.50,
    crop_n_layers=1,
    crop_n_points_downscale_factor=1,
    crop_overlap_ratio=512 / 1500,
    box_nms_thresh=0.45,
    min_mask_region_area=0
)

# 4. Procesamiento en lote
archivos_encontrados = set()
for ext in ["*.jpg", "*.JPG", "*.jpeg", "*.JPEG", "*.png", "*.PNG", "*.tif", "*.TIF"]:
    archivos_encontrados.update(glob.glob(os.path.join(input_folder, ext)))

lista_fotos = sorted(list(archivos_encontrados))
print(f"Se encontraron {len(lista_fotos)} imágenes en {input_folder}.\n")

tiempo_inicio_total = time.time()

for ruta_imagen in lista_fotos:
    nombre_archivo = os.path.basename(ruta_imagen)
    nombre_foto = os.path.splitext(nombre_archivo)[0]
    
    if nombre_foto not in CONFIG_FOTOS:
        continue

    config = CONFIG_FOTOS[nombre_foto]
    cutoff = config['cutoff']
    pixels_a_um = config['scale']
    if pixels_a_um <= 0:
        continue

    print(f"--> Procesando: {nombre_foto} (Escala: {pixels_a_um} um/px | Cutoff: {cutoff} um)")
    t_inicio_foto = time.time()

    plt.close('all')
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    try:
        image_bgr = cv2.imread(ruta_imagen)
        if image_bgr is None:
            continue

        image_rgb_orig = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        input_img_gray = img_as_ubyte(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY))
        
        image_rgb_clahe = realce_clahe_lab(image_bgr)

        with torch.no_grad():
            with torch.autocast(device_type="cuda" if torch.cuda.is_available() else "cpu", dtype=torch.float16):
                masks = mask_generator.generate(image_rgb_clahe)

        labeled_array = np.zeros(image_rgb_orig.shape[:2], dtype=np.uint32)
        masks_ordenadas = sorted(masks, key=lambda x: x['area'], reverse=True)
        for idx, m in enumerate(masks_ordenadas, start=1):
            labeled_array[m['segmentation']] = idx

        labeled_array, _, _ = relabel_sequential(labeled_array)

        imsave(f"{output_folder}{nombre_foto}_labeled.tif", labeled_array.astype(np.uint16), check_contrast=False)
        overlay_color = img_as_ubyte(label2rgb(labeled_array, image=image_rgb_orig, bg_label=0, alpha=0.35))
        imsave(f"{output_folder}{nombre_foto}_MASCARAS_COLOR.png", overlay_color)

        # Morfometría de los granos
        clusters = measure.regionprops(labeled_array, input_img_gray)
        
        data_rows = []
        for prop in clusters:
            eq_diam = getattr(prop, 'equivalent_diameter_area', getattr(prop, 'equivalent_diameter', 0))
            ori_deg = (prop.orientation * (180 / np.pi)) % 180
            data_rows.append({
                'Label': prop.label,
                'Area': prop.area * (pixels_a_um ** 2),
                'equivalent_diameter': eq_diam * pixels_a_um,
                'MajorAxisLength': prop.major_axis_length * pixels_a_um,
                'MinorAxisLength': prop.minor_axis_length * pixels_a_um,
                'Perimeter': prop.perimeter * pixels_a_um,
                'orientation': ori_deg
            })

        estad = pd.DataFrame(data_rows)
        if not estad.empty:
            estad = estad[(estad['MinorAxisLength'] > 0.001) & 
                          (estad['Perimeter'] > 0.001) & 
                          (estad['equivalent_diameter'] >= MIN_SIZE_MICRONS)]

        if not estad.empty and (nombre_foto in FOTOS_SOLO_CLASTOS):
            estad = estad[estad['equivalent_diameter'] >= cutoff]

        if estad.empty:
            print(f" [!] {nombre_foto}: Sin granos válidos ({time.time() - t_inicio_foto:.2f}s). Saltando.")
            continue

        estad['AR_indiv'] = estad['MajorAxisLength'] / estad['MinorAxisLength']
        estad.to_csv(f"{output_folder}{nombre_foto}_GRANOS_DETALLE.csv", index=False)

        # Granos recristalizados
        limite_forma = 2.5
        estad_r_total = estad[estad['equivalent_diameter'] < cutoff]
        cuarzo_r = estad_r_total[estad_r_total['AR_indiv'] <= limite_forma]
        
        d_mean = estad['equivalent_diameter'].mean()
        Ar_mean = estad['Area'].mean()
        p_mean = estad['Perimeter'].mean()
        a_mean = estad['MajorAxisLength'].mean()
        b_mean = estad['MinorAxisLength'].mean()
        
        AR = a_mean / b_mean if b_mean > 0 else 0
        r1 = p_mean / 6.28 
        r2 = np.sqrt(Ar_mean / 3.14) 
        S = r1 / r2 if r2 > 0 else 0 

        if not cuarzo_r.empty:
            d_mean_r = cuarzo_r['equivalent_diameter'].mean() 
            d_rms_r = np.sqrt(np.mean((cuarzo_r['equivalent_diameter']) ** 2)) 
            Ar_mean_r = cuarzo_r['Area'].mean() 
            p_mean_r = cuarzo_r['Perimeter'].mean() 
            a_mean_r = cuarzo_r['MajorAxisLength'].mean() 
            b_mean_r = cuarzo_r['MinorAxisLength'].mean() 
            AR_r = a_mean_r / b_mean_r if b_mean_r > 0 else 0
            r1_r = p_mean_r / 6.28
            r2_r = np.sqrt(Ar_mean_r / 3.14)
            S_r = r1_r / r2_r if r2_r > 0 else 0
        else:
            d_mean_r = d_rms_r = Ar_mean_r = p_mean_r = a_mean_r = b_mean_r = AR_r = r1_r = r2_r = S_r = 0


        # Histogramas
        plt.figure()
        sns.histplot(estad['equivalent_diameter'], stat='frequency', kde=False, color='orange', fill=True)
        plt.ylabel('frecuencia')
        plt.xlabel(r'diámetro [$\mu$m]')
        plt.savefig(f"{output_folder}{nombre_foto}_HIST-GRANOS.png")
        plt.close()

        plt.figure()
        if not cuarzo_r.empty:
            sns.histplot(cuarzo_r['equivalent_diameter'], stat='frequency', kde=False, color='orange', bins=25, fill=True)
            plt.axvline(x=40, color='red', linestyle='--')
            plt.ylabel('frecuencia')
            plt.xlim(0, cutoff)
            plt.xlabel(r'diámetro [$\mu$m]')
            plt.axvline(x=cutoff, color='blue', linestyle='--')
            plt.savefig(f"{output_folder}{nombre_foto}_HIST-GRANOS_RECR.png")
            plt.close()

        # Dimensión fractal
        # Granos con resolución suficiente (>= 4 píxeles)
        d_min_res = pixels_a_um * 4.0
        
        df_frac_tot = estad[estad['equivalent_diameter'] >= d_min_res].copy()
        
        if len(df_frac_tot) > 10:
            relacion_P_d = df_frac_tot['Perimeter'] / (np.pi * df_frac_tot['equivalent_diameter'])
            escala_d = df_frac_tot['equivalent_diameter'] / d_min_res
            
            D_indiv_tot = 1.0 + (np.log(np.maximum(1.0, relacion_P_d)) / np.log(np.maximum(np.e, escala_d)))
            slope_total = round(float(np.median(D_indiv_tot)), 2)
            
            x_tot = np.log(df_frac_tot['equivalent_diameter'].values)
            y_tot = np.log(df_frac_tot['Perimeter'].values)
            reg_tot = stats.linregress(x_tot, y_tot)
            R2_total = round(float(reg_tot.rvalue ** 2), 3)
            inter_total = reg_tot.intercept
        else:
            slope_total, inter_total, R2_total = 1.0, 0.0, 0.0

        df_frac_rec = cuarzo_r[cuarzo_r['equivalent_diameter'] >= d_min_res].copy()
        
        if len(df_frac_rec) > 10:
            relacion_P_d_r = df_frac_rec['Perimeter'] / (np.pi * df_frac_rec['equivalent_diameter'])
            escala_d_r = df_frac_rec['equivalent_diameter'] / d_min_res
            
            D_indiv_rec = 1.0 + (np.log(np.maximum(1.0, relacion_P_d_r)) / np.log(np.maximum(np.e, escala_d_r)))
            slope_recr = round(float(np.median(D_indiv_rec)), 2)
            
            x_rec = np.log(df_frac_rec['equivalent_diameter'].values)
            y_rec = np.log(df_frac_rec['Perimeter'].values)
            reg_r = stats.linregress(x_rec, y_rec)
            R2_recr = round(float(reg_r.rvalue ** 2), 3)
            inter_recr = reg_r.intercept
        else:
            slope_recr, inter_recr, R2_recr = 1.0, 0.0, 0.0

        if len(df_frac_tot) > 10:
            plt.figure(figsize=(6, 5))
            x_raw_tot = np.log(df_frac_tot['equivalent_diameter'].values)
            y_raw_tot = np.log(df_frac_tot['Perimeter'].values)
            plt.scatter(x_raw_tot, y_raw_tot, alpha=0.45, color='gray', edgecolors='none', s=16, label='Granos totales')
            
            x_vals = np.linspace(x_raw_tot.min(), x_raw_tot.max(), 100)
            plt.plot(x_vals, np.log(np.pi) + slope_total * x_vals - (slope_total - 1.0) * np.log(d_min_res), 
                     'k--', linewidth=1.5, label=f'Total: D={slope_total:.2f} (R²={R2_total:.3f})')
            
            if len(df_frac_rec) > 10:
                x_raw_rec = np.log(df_frac_rec['equivalent_diameter'].values)
                y_raw_rec = np.log(df_frac_rec['Perimeter'].values)
                plt.scatter(x_raw_rec, y_raw_rec, alpha=0.6, color='royalblue', edgecolors='none', s=16, label='Recristalizados')
                x_r_vals = np.linspace(x_raw_rec.min(), x_raw_rec.max(), 100)
                plt.plot(x_r_vals, np.log(np.pi) + slope_recr * x_r_vals - (slope_recr - 1.0) * np.log(d_min_res), 
                         'b-', linewidth=1.5, label=f'Recr: D={slope_recr:.2f} (R²={R2_recr:.3f})')
            
            plt.xlabel(r'$\ln(\text{Diámetro})$')
            plt.ylabel(r'$\ln(\text{Perímetro})$')
            plt.title(f'Dimensión Fractal - {nombre_foto}')
            plt.legend(loc='upper left', fontsize=8)
            plt.grid(True, linestyle=':', alpha=0.6)
            plt.tight_layout()
            plt.savefig(f"{output_folder}{nombre_foto}_FRACTAL.png", dpi=300)
            plt.close('all')

        # Paleopiezometría, termometría y leyes de flujo
        def sigma(d, b, R): 
            return (d / b) ** (1 / R) if d > 0 else 0

        bT, RT = 1.45E4, -1.47
        bM, RM = 4.07E3, -1.4
        bK, RK = 4.9E2, -0.59
        bS, RS = 3631, -1.26

        S_T = sigma(d_mean_r, bT, RT)
        S_M = sigma(d_mean_r, bM, RM)
        S_K = sigma(d_mean_r, bK, RK)
        S_S = sigma(d_rms_r, bS, RS)

        def mecrecr(d):
            if 3 < d <= 40: 
                return (d + 39.09) / 0.15
            elif 40 < d <= 120: 
                return (d + 81) / 0.3125
            elif 120 < d <= 1620: 
                return (d + 16360) / 30
            else: 
                return 0

        cuarzo_r = cuarzo_r.copy()
        cuarzo_r['T'] = cuarzo_r['equivalent_diameter'].map(mecrecr)
        estad_r_plt = cuarzo_r[cuarzo_r['T'] > 0]

        def td(A, Q, n, T):
            TK = T + 273
            R = 8.3145 
            return A * (S_S ** n) * np.exp(-Q / (R * TK))

        AK, QK, nK = 1.7E-7, 134000, 2.7
        AK89, QK89, nK89 = 5.05E-6, 145000, 2.6
        AKT, QKT, nKT = 1.58E-5, 134000, 2.6
        AP, QP, nP = 6.5E-8, 135000, 2.6
        APr, QPr, nPr = 4.4E-2, 230946.2, 2.6
        AH, QH, nH = 6.30957E-12, 134000, 4
        
        def td_D(D_in, T):
            TK = T + 273 
            rho = 6.444E2 
            phi = 9.34E-2 
            return 10 ** ((D_in - 1.08 - rho / TK) / phi)

        if not estad_r_plt.empty:
            T_MAX = round(estad_r_plt['T'].max(), 2)
            T_MIN = round(estad_r_plt['T'].min(), 2)
            T_MEAN = round(estad_r_plt['T'].mean(), 2)
            
            D_calc = slope_recr if slope_recr > 0 else slope_total

            eK_MAX, eK_MEAN, eK_MIN = td(AK, QK, nK, T_MAX), td(AK, QK, nK, T_MEAN), td(AK, QK, nK, T_MIN)
            eK89_MAX, eK89_MEAN, eK89_MIN = td(AK89, QK89, nK89, T_MAX), td(AK89, QK89, nK89, T_MEAN), td(AK89, QK89, nK89, T_MIN)
            eKT_MAX, eKT_MEAN, eKT_MIN = td(AKT, QKT, nKT, T_MAX), td(AKT, QKT, nKT, T_MEAN), td(AKT, QKT, nKT, T_MIN)
            eP_MAX, eP_MEAN, eP_MIN = td(AP, QP, nP, T_MAX), td(AP, QP, nP, T_MEAN), td(AP, QP, nP, T_MIN)
            ePr_MAX, ePr_MEAN, ePr_MIN = td(APr, QPr, nPr, T_MAX), td(APr, QPr, nPr, T_MEAN), td(APr, QPr, nPr, T_MIN)
            eH_MAX, eH_MEAN, eH_MIN = td(AH, QH, nH, T_MAX), td(AH, QH, nH, T_MEAN), td(AH, QH, nH, T_MIN)
            eD_MAX, eD_MEAN, eD_MIN = td_D(D_calc, T_MAX), td_D(D_calc, T_MEAN), td_D(D_calc, T_MIN)

            T_lin = np.linspace(estad_r_plt['T'].min(), estad_r_plt['T'].max(), 100)
            plt.figure(figsize=(10, 6))
            ax1 = plt.gca()
            ax1.scatter(T_lin, td(AK, QK, nK, T_lin), label='Koch, 1983', s=0.5)
            ax1.scatter(T_lin, td(AK89, QK89, nK89, T_lin), label='Koch et al., 1989', s=0.5)
            ax1.scatter(T_lin, td(AKT, QKT, nKT, T_lin), label='Kronenberg y Tullis, 1984', s=0.5)
            ax1.scatter(T_lin, td(AP, QP, nP, T_lin), label='Paterson y Luan, 1990', s=0.5)
            ax1.scatter(T_lin, td(APr, QPr, nPr, T_lin), label='Parrish et al., 1976', s=0.5)
            ax1.scatter(T_lin, td(AH, QH, nH, T_lin), label='Hirth et al., 2001', s=0.5)
            ax1.scatter(T_lin, td_D(D_calc, T_lin), label='Takahashi et al., 1998', s=0.5)
            plt.yscale('log')
            plt.ylabel(r'$\dot{\varepsilon}$ [s$^{-1}$]')
            plt.xlabel('T (°C)')
            plt.xscale('log')
            plt.xlim(1400, 200)
            plt.axvline(x=estad_r_plt['T'].max(), label=f"T max ({int(round(T_MAX, 0))}°C)", color='red', linestyle='dashed')
            plt.axvline(x=estad_r_plt['T'].mean(), label=f"T mean ({int(round(T_MEAN, 0))}°C)", color='red', linestyle='dotted')
            plt.axvline(x=estad_r_plt['T'].min(), label=f"T min ({int(round(T_MIN, 0))}°C)", color='red', linestyle='dashdot')
            plt.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=3, fancybox=False, shadow=False)
            plt.axline((800, 1e-8), (400, 1e-14), color='black', linewidth=1, linestyle=(5, (10, 3)))
            plt.axline((800, 1e-6), (400, 1e-12), color='black', linewidth=1, linestyle=(5, (10, 3)))
            plt.text(1250, 1e-7, s='GBM', fontsize=12, color='black')
            plt.text(880, 1e-7, s='SGR', fontsize=12, color='black')
            plt.text(3e2, 1e-7, s='BLG', fontsize=12, color='black')
            plt.tight_layout()
            plt.savefig(f"{output_folder}{nombre_foto}_TASAS.png")
            plt.close()

        else:
            T_MAX = T_MIN = T_MEAN = 0
            eK_MAX = eK_MEAN = eK_MIN = 0
            eK89_MAX = eK89_MEAN = eK89_MIN = 0
            eKT_MAX = eKT_MEAN = eKT_MIN = 0
            eP_MAX = eP_MEAN = eP_MIN = 0
            ePr_MAX = ePr_MEAN = ePr_MIN = 0
            eH_MAX = eH_MEAN = eH_MIN = 0
            eD_MAX = eD_MEAN = eD_MIN = 0

        # Recristalización por BLG y SGR
        por_rec = cuarzo_r['Area'].sum() / estad['Area'].sum() if not estad.empty else 0
        cutoff_blg = 40 
        cuarzo_blg = cuarzo_r[cuarzo_r['equivalent_diameter'] < cutoff_blg]
        cuarzo_sgr = cuarzo_r[cuarzo_r['equivalent_diameter'] >= cutoff_blg]
        por_blg = len(cuarzo_blg) / len(cuarzo_r) if len(cuarzo_r) > 0 else 0
        por_sgr = len(cuarzo_sgr) / len(cuarzo_r) if len(cuarzo_r) > 0 else 0

        # SPO y kappa
        clastos_elong = estad[(estad['equivalent_diameter'] >= cutoff) & (estad['AR_indiv'] > 1.5)]
        theta_clastos, R_clastos, k_clastos = calcular_spo_axial(clastos_elong['orientation'].values)
        if len(clastos_elong) >= 3:
            graficar_rosa_spo(
                clastos_elong['orientation'].values,
                f"SPO Clastos (n={len(clastos_elong)} | {theta_clastos}° | R={R_clastos}% | κ={k_clastos})\n{nombre_foto}",
                f"{output_folder}{nombre_foto}_ROSA_CLASTOS.png"
            )

        neoblastos_elong = estad[(estad['equivalent_diameter'] < cutoff) & (estad['AR_indiv'] >= 1.5) & (estad['AR_indiv'] <= 2.5)]
        theta_recr, R_recr, k_recr = calcular_spo_axial(neoblastos_elong['orientation'].values)
        if len(neoblastos_elong) >= 3:
            graficar_rosa_spo(
                neoblastos_elong['orientation'].values,
                f"SPO Recristalizados (n={len(neoblastos_elong)} | {theta_recr}° | R={R_recr}% | κ={k_recr})\n{nombre_foto}",
                f"{output_folder}{nombre_foto}_ROSA_RECR.png"
            )

        # Tabla resumen
        resumen = pd.DataFrame({
            'Foto': [nombre_foto, nombre_foto, ""],
            'Granos': ['todos', 'recristalizados (Qz)', ""],
            'n': [len(estad), len(cuarzo_r), ""],
            'Area': [round(Ar_mean, 2), round(Ar_mean_r, 2), ""],
            'DiametroEquivalente': [round(d_mean, 2), round(d_mean_r, 2), ""], 
            'AR': [round(AR, 2), round(AR_r, 2), ""],
            'S': [round(S, 2), round(S_r, 2), ""],
            'D': [round(slope_total, 2), round(slope_recr, 2), ""],
            'R2_Fractal': [round(R2_total, 3), round(R2_recr, 3), ""],
            'Twiss (MPa)': [round(S_T, 2), "", ""], 
            'Mercier (MPa)': [round(S_M, 2), "", ""],
            'Koch (MPa)': [round(S_K, 2), "", ""],
            'Stipp_Tullis (MPa)': [round(S_S, 2), "", ""], 
            'T (°C)': [T_MAX, T_MEAN, T_MIN],
            'eK (s-1)': [eK_MAX, eK_MEAN, eK_MIN],
            'eK89 (s-1)': [eK89_MAX, eK89_MEAN, eK89_MIN], 
            'eKT (s-1)': [eKT_MAX, eKT_MEAN, eKT_MIN],
            'eP (s-1)': [eP_MAX, eP_MEAN, eP_MIN],
            'ePr (s-1)': [ePr_MAX, ePr_MEAN, ePr_MIN], 
            'eH (s-1)': [eH_MAX, eH_MEAN, eH_MIN], 
            'eD (s-1)': [eD_MAX, eD_MEAN, eD_MIN],
            '% recrist (Qz)': [round(por_rec * 100, 2), "", ""],
            '% BLG': [round(por_blg * 100, 2), "", ""],
            '% SGR': [round(por_sgr * 100, 2), "", ""],
            'SPO Clastos (deg)': [theta_clastos, "", ""],
            'R Clastos (%)': [R_clastos, "", ""],
            'Kappa Clastos': [k_clastos, "", ""],
            'SPO Recr (deg)': ["", theta_recr, ""],
            'R Recr (%)': ["", R_recr, ""],
            'Kappa Recr': ["", k_recr, ""]
        })

        resumen.to_csv(f'{output_folder}RESUMEN_{nombre_foto}.csv', index=False)

        # Coeficiente de textura (TC)
        matriz_area_limite = np.pi * ((cutoff / 2) ** 2)
        if cutoff > 0 and nombre_foto in FOTOS_SOLO_CLASTOS:
            AG = estad[estad['Area'] > matriz_area_limite]
            area_granos_matriz = AG['Area'].sum()
        else:
            area_granos_matriz = estad['Area'].sum()

        area_total_imagen = image_rgb_orig.shape[0] * image_rgb_orig.shape[1] * (pixels_a_um ** 2)
        AW = area_granos_matriz / area_total_imagen if area_total_imagen > 0 else 0

        N0_ax = estad[estad['AR_indiv'] <= 2].copy()
        N1_ax = estad[estad['AR_indiv'] > 2].copy()
        N0, N1 = len(N0_ax), len(N1_ax)

        FF0 = np.mean(4 * np.pi * (N0_ax['Area'] / (N0_ax['Perimeter'] ** 2))) if not N0_ax.empty else 0
        FF1 = np.mean(4 * np.pi * (N1_ax['Area'] / (N1_ax['Perimeter'] ** 2))) if not N1_ax.empty else 0
        AR1 = np.mean(N1_ax['MajorAxisLength'] / N1_ax['MinorAxisLength']) if not N1_ax.empty else 0
        AR0 = np.mean(N0_ax['MajorAxisLength'] / N0_ax['MinorAxisLength']) if not N0_ax.empty else 0

        if N1 > 1:
            angulos = N1_ax['orientation'].values
            if N1 > 800:
                np.random.seed(42)
                angulos = np.random.choice(angulos, size=800, replace=False)
                N1_c = 800
            else:
                N1_c = N1
            i_idx, j_idx = np.triu_indices(N1_c, k=1)
            diffs = np.abs(angulos[i_idx] - angulos[j_idx])
            lista_angulos_agudos = np.where(diffs <= 90, diffs, 180 - diffs)
            
            bins = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90]
            counts, _ = np.histogram(lista_angulos_agudos, bins=bins)
            suma_ponderada = sum([counts[i] * (i + 1) for i in range(len(counts))])
            a_comb = N1_c * (N1_c - 1) / 2
            AF1 = (suma_ponderada / a_comb) / 5 if a_comb > 0 else 0
        else:
            AF1 = 0

        denom = N0 + N1
        if denom > 0 and FF0 > 0.0001: 
            TC_val = ((N0 / (denom * FF0)) + ((N1 * AR1 * AF1) / denom)) * AW
        else:
            TC_val = 0

        resumen_TC = pd.DataFrame({
            'FOTO': [nombre_foto], 'TOTAL GRANOS': [len(estad)], 'AR0': [round(AR0, 2)], 'FF1': [round(FF1, 2)],
            'AW': [round(AW, 2)], 'N0': [N0], 'N1': [N1], 'FF0': [round(FF0, 2)], 'AR1': [round(AR1, 2)],
            'AF1': [round(AF1, 2)], 'TC': [round(TC_val, 2)]
        })
        resumen_TC.to_csv(f'{output_folder}RESUMEN_TC_{nombre_foto}.csv', index=False)

        t_foto = time.time() - t_inicio_foto
        mins_f, segs_f = int(t_foto // 60), t_foto % 60
        t_str = f"{mins_f}m {segs_f:.1f}s" if mins_f > 0 else f"{segs_f:.2f}s"
        print(f"--> Finalizado {nombre_foto} en {t_str} (Granos: {len(estad)}, Recr: {len(cuarzo_r)}).")

    except Exception as e:
        print(f"ERROR PROCESANDO {nombre_foto}: {e}")

    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

# 5. Tablas finales
def extrae_num(f):
    base = os.path.splitext(os.path.basename(f))[0].split('_')[-1]
    return int(base) if base.isdigit() else 9999

t_lote = time.time() - tiempo_inicio_total

print(f"Lote completo procesado en: {int(t_lote // 60)}m {t_lote % 60:.1f}s")

files_micro = sorted(glob.glob(os.path.join(output_folder, "RESUMEN_*.csv")), key=extrae_num)
files_micro = [f for f in files_micro if "MASTER" not in f and "RESUMEN_TC_" not in f]

files_tc = sorted(glob.glob(os.path.join(output_folder, "RESUMEN_TC_*.csv")), key=extrae_num)
files_tc = [f for f in files_tc if "MASTER" not in f]

if files_micro:
    df_micro_total = pd.concat((pd.read_csv(f) for f in files_micro), ignore_index=True)
    df_micro_total.to_csv(f"{output_folder}MASTER_RESUMEN_TOTAL.csv", index=False)
    print("--> Archivo MASTER_RESUMEN_TOTAL.csv generado con éxito.")

if files_micro and files_tc:
    df_tc_total = pd.concat((pd.read_csv(f) for f in files_tc), ignore_index=True)
    with pd.ExcelWriter(f"{output_folder}MASTER_MICROESTRUCTURA_Y_TC.xlsx") as writer:
        df_micro_total.to_excel(writer, sheet_name="Microestructura", index=False)
        df_tc_total.to_excel(writer, sheet_name="TC_Textura", index=False)
    print("--> Libro MASTER_MICROESTRUCTURA_Y_TC.xlsx generado con éxito.")
    
# 6. Gráficos de síntesis
def asignar_formacion(foto):
    if foto in ['P1C', 'P2C', 'P3C', 'P4C', 'P38C', 'P39C']:
        return 'Napostá'
    elif foto in ['P14C', 'P16C', 'P17C', 'P20C']:
        return 'Providencia'
    elif foto in ['P5C', 'P6C', 'P23C', 'P24C', 'P26C', 'P28C']:
        return 'Lolén'
    elif foto in ['P7C', 'P30C', 'P32C', 'P33C']:
        return 'Sauce Grande'
    return 'Otra'

orden_form = ['Napostá', 'Providencia', 'Lolén', 'Sauce Grande']
colores_formacion = {
    'Napostá': '#1f77b4',
    'Providencia': '#d62728',
    'Lolén': '#2ca02c',
    'Sauce Grande': '#000000'
}

sns.set_theme(style='whitegrid')

# 7. Granos totales y recristalizados
if files_micro and not df_micro_total.empty:
    df_plot = df_micro_total[
        df_micro_total['Granos'].isin(['todos', 'recristalizados (Qz)'])
    ].copy()

    df_plot['Formacion'] = df_plot['Foto'].apply(asignar_formacion)
    df_plot['Formacion'] = pd.Categorical(df_plot['Formacion'], categories=orden_form, ordered=True)

    df_plot['Kappa'] = np.where(
        df_plot['Granos'] == 'todos',
        df_plot['Kappa Clastos'],
        df_plot['Kappa Recr'],
    )

    columnas_num = ['DiametroEquivalente', 'D', 'AR', 'Kappa', 'S', '% recrist (Qz)']
    for col_num in columnas_num:
        df_plot[col_num] = pd.to_numeric(df_plot[col_num], errors='coerce')
        if col_num != '% recrist (Qz)':
            df_plot.loc[(df_plot['Granos'] == 'recristalizados (Qz)') & (df_plot[col_num] == 0), col_num] = np.nan

    df_plot['Poblacion'] = df_plot['Granos'].map({'todos': 'Granos Totales', 'recristalizados (Qz)': 'Recristalizados'})
    marcadores_pob = {'Granos Totales': 'o', 'Recristalizados': 'D'}

    parametros_dobles = [
        ('DiametroEquivalente', 'diametro', 'Diámetro de grano (d)', r'Diámetro equivalente $d$ [$\mu$m]'),
        ('D', 'fractal', 'Dimensión Fractal (D)', r'Dimensión Fractal $D$'),
        ('AR', 'AR', 'Relación de aspecto (AR)', r'Relación de aspecto $AR$'),
        ('Kappa', 'kappa', 'Concentración SPO (κ)', r'Parámetro de concentración $\kappa$'),
        ('S', 'S', 'Sutura de borde de grano (S)', r'Sutura de borde de grano $S$')
    ]

    for col, archivo_tag, titulo_var, label_x in parametros_dobles:
        fig, ax = plt.subplots(figsize=(8, 4.5))

        for pob, marker_tipo in marcadores_pob.items():
            sub_df = df_plot[df_plot['Poblacion'] == pob]
            if not sub_df.empty:
                sns.stripplot(
                    data=sub_df, x=col, y='Formacion', hue='Formacion',
                    palette=colores_formacion, marker=marker_tipo, size=4,
                    jitter=0.2, alpha=0.45, legend=False, zorder=1, ax=ax
                )

        for pob, marker_tipo in marcadores_pob.items():
            sub_df = df_plot[df_plot['Poblacion'] == pob]
            if not sub_df.empty:
                sns.pointplot(
                    data=sub_df, x=col, y='Formacion', hue='Formacion',
                    palette=colores_formacion, estimator=np.nanmean, errorbar=None,
                    markers=marker_tipo, markersize=4, linestyle='none',
                    legend=False, zorder=2, ax=ax
                )

        sns.despine(bottom=True, left=True)

        legend_elements = [
            plt.Line2D([0], [0], marker='o', color='w', label='Granos Totales', markerfacecolor='#555555', markersize=6),
            plt.Line2D([0], [0], marker='D', color='w', label='Recristalizados', markerfacecolor='#555555', markersize=6)
        ]
        ax.legend(handles=legend_elements, title='Población', loc='lower right', frameon=True)
        ax.set_xlabel(label_x, fontsize=10)
        ax.set_ylabel('Formación', fontsize=10)

        plt.tight_layout()
        plt.savefig(f'{output_folder}SINTESIS_{archivo_tag}.png', dpi=300)
        plt.close('all')

    # Recristalización dinámica
    df_rec = df_plot[(df_plot['Granos'] == 'todos') & (df_plot['% recrist (Qz)'].notna())].copy()
    fig, ax = plt.subplots(figsize=(8, 4.5))

    sns.stripplot(
        data=df_rec, x='% recrist (Qz)', y='Formacion', hue='Formacion',
        palette=colores_formacion, marker='o', alpha=0.5, size=4,
        jitter=0.2, legend=False, zorder=1, ax=ax
    )
    sns.pointplot(
        data=df_rec, x='% recrist (Qz)', y='Formacion', hue='Formacion',
        palette=colores_formacion, estimator=np.nanmean, errorbar=None,
        marker='D', markersize=4, linestyle='none', legend=False, zorder=2, ax=ax
    )

    sns.despine(bottom=True, left=True)
    ax.set_xlabel('Recristalización dinámica (%)', fontsize=10)
    ax.set_ylabel('Formación', fontsize=10)

    plt.tight_layout()
    plt.savefig(f'{output_folder}SINTESIS_porc_recrist.png', dpi=300)
    plt.close('all')

# 8. Coeficiente de textura (TC)
if files_tc and not df_tc_total.empty:
    df_tc_plot = df_tc_total.copy()
    df_tc_plot['Formacion'] = df_tc_plot['FOTO'].apply(asignar_formacion)
    df_tc_plot['Formacion'] = pd.Categorical(df_tc_plot['Formacion'], categories=orden_form, ordered=True)
    df_tc_plot['TC'] = pd.to_numeric(df_tc_plot['TC'], errors='coerce')

    fig, ax = plt.subplots(figsize=(8, 4.5))

    sns.stripplot(
        data=df_tc_plot, x='TC', y='Formacion', hue='Formacion',
        palette=colores_formacion, marker='o', alpha=0.55, size=5,
        jitter=0.2, legend=False, zorder=1, ax=ax
    )
    sns.pointplot(
        data=df_tc_plot, x='TC', y='Formacion', hue='Formacion',
        palette=colores_formacion, estimator=np.nanmean, errorbar=None,
        marker='D', markersize=5, linestyle='none', legend=False, zorder=2, ax=ax
    )

    sns.despine(bottom=True, left=True)
    ax.set_xlabel(r'Coeficiente de Textura ($TC$)', fontsize=10)
    ax.set_ylabel('Formación', fontsize=10)

    plt.tight_layout()
    plt.savefig(f'{output_folder}SINTESIS_TC.png', dpi=300)
    plt.close('all')
    print("--> Gráficos de síntesis generados (incluyendo SINTESIS_TC.png).", flush=True)
