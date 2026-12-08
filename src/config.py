"""Rutas e hiperparámetros por defecto (celdas 1, 8 y 10 del notebook)."""
import os

# Rutas
DATA_DIR = '/content/drive/MyDrive/TP IA - Detección de Endometriosis/Dataset - Endometriosis/UT-EndoMRI'
D2_DIR = os.path.join(DATA_DIR, 'D2_TCPW')
OUT_DIR = os.path.join(DATA_DIR, 'procesado_T2FS_ut')

# Reproducibilidad
SEED = 42

# División train / val / test (el resto va a test)
FRAC_TRAIN = 0.70
FRAC_VAL = 0.15

# Preprocesamiento
IMG_SIZE = 256        # todos los cortes se llevan a 256x256 píxeles
FRAC_VACIOS = 0.20    # 20% de los cortes SIN útero de cada paciente

# Entrenamiento
BATCH = 16            # cortes por lote
ROT_MAX = 10          # grados de rotación máxima
BRILLO = 0.10         # desplazamiento de intensidad (sobre imagen z-score)
CONTRASTE = 0.10      # factor multiplicativo ±10%
EPOCAS = 100
LR = 1e-4             # Adam; bajo porque el encoder ya viene preentrenado
UMBRAL = 0.5
NOMBRE = 'base'
# Early stopping: solo se aplica si se pasan explícitamente a train.entrenar(...)
PACIENCIA = 10        # épocas seguidas sin mejorar el Dice de val antes de cortar
MIN_DELTA = 1e-3      # mejora mínima del Dice de val para que cuente

# nnU-Net v2 con ResEnc M (notebook nnUNet_ResEncM_Utero.ipynb)
NNUNET_ID = 501
NNUNET_NOMBRE = 'Dataset501_UteroT2FS'
NNUNET_PLANNER = 'nnUNetPlannerResEncM'
NNUNET_PLANS = 'nnUNetResEncUNetMPlans'
NNUNET_CONFIG = '3d_fullres'
NNUNET_EPOCAS = 100       # en una T4 gratis: ~4-7 h; con 250, ~10-17 h (varias sesiones)
NNUNET_GUARDAR_CADA = 10  # épocas entre checkpoints (nnU-Net trae 50 por defecto)
NNUNET_RAW = '/content/nnUNet_raw'                    # local: se rearma en cada sesión
NNUNET_PREPROCESSED = '/content/nnUNet_preprocessed'  # local: rápido de leer
NNUNET_RESULTS = os.path.join(DATA_DIR, 'nnUNet_results')  # en Drive: sobrevive a los cortes

# nnU-Net de ovario (notebook nnUNet_ResEncM_Ovario.ipynb): mismo preset, carpetas propias
OUT_DIR_OV = os.path.join(DATA_DIR, 'procesado_T2FS_ov')                 # UNet de ovario (split, CSV)
NNUNET_OV_ID = 502
NNUNET_OV_NOMBRE = 'Dataset502_OvarioT2FS'
NNUNET_OV_OUT_DIR = os.path.join(DATA_DIR, 'nnUNet_ovario')              # split, tablas, figuras
NNUNET_OV_RESULTS = os.path.join(NNUNET_OV_OUT_DIR, 'nnUNet_results')    # modelo y predicciones
