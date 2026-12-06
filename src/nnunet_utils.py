"""Helpers para entrenar nnU-Net v2 (ResEnc M) con los mismos pacientes que la UNet 2D.

nnU-Net hace su propio preprocesamiento, entrenamiento, inferencia y posprocesamiento.
Acá solo se arma el dataset en su formato, se fija el split y se evalúa con las
mismas métricas que la UNet (evaluate.metricas) para que la comparación sea justa.
"""
import glob
import inspect
import json
import os
import re
import shutil

import nibabel as nib
import numpy as np
import pandas as pd

from . import config
from .evaluate import metricas
from .utils import cargar


def configurar_entorno(raw=config.NNUNET_RAW, pre=config.NNUNET_PREPROCESSED,
                       res=config.NNUNET_RESULTS, n_proc=None, compilar=False):
    """Variables de entorno que lee nnU-Net (también las heredan los comandos `!nnUNetv2_...`).

    n_proc: procesos para la aumentación de datos; por defecto, todos los CPU de la máquina
    (T4: 2, L4/A100: más). Devuelve ese número para usarlo en los `-np` de los comandos.
    compilar: activa torch.compile (el default de nnU-Net); conviene en L4/A100, no en T4.
    """
    n_proc = n_proc or os.cpu_count() or 2
    for d in (raw, pre, res):
        os.makedirs(d, exist_ok=True)
    os.environ['nnUNet_raw'] = raw
    os.environ['nnUNet_preprocessed'] = pre
    os.environ['nnUNet_results'] = res
    os.environ['nnUNet_n_proc_DA'] = str(n_proc)
    os.environ['nnUNet_compile'] = 't' if compilar else 'f'
    return n_proc


def nombre_trainer(epocas=config.NNUNET_EPOCAS):
    return f'nnUNetTrainer_{epocas}epochs_colab'


def instalar_trainer(epocas=config.NNUNET_EPOCAS, guardar_cada=config.NNUNET_GUARDAR_CADA):
    """Crea un trainer = nnUNetTrainer con menos épocas y checkpoints más seguidos.

    nnU-Net busca los trainers dentro de su propio paquete, así que el archivo se escribe ahí
    (hay que volver a correrlo en cada sesión de Colab). La firma de __init__ se copia de la
    versión instalada, porque nnU-Net la guarda en el checkpoint y cambia entre versiones.
    """
    import nnunetv2
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

    params = [p for p in inspect.signature(nnUNetTrainer.__init__).parameters.values()
              if p.name != 'self']
    firma = []
    for p in params:
        if p.default is inspect.Parameter.empty:
            firma.append(p.name)
        elif p.name == 'device':
            firma.append("device=torch.device('cuda')")
        else:
            firma.append(f'{p.name}={p.default!r}')
    llamada = ', '.join(f'{p.name}={p.name}' for p in params)

    nombre = nombre_trainer(epocas)
    codigo = (
        'import torch\n'
        'from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer\n\n\n'
        f'class {nombre}(nnUNetTrainer):\n'
        f'    def __init__(self, {", ".join(firma)}):\n'
        f'        super().__init__({llamada})\n'
        f'        self.num_epochs = {int(epocas)}\n'
        f'        self.save_every = {int(guardar_cada)}\n'
    )
    ruta = os.path.join(os.path.dirname(nnunetv2.__file__), 'training', 'nnUNetTrainer',
                        f'{nombre}.py')
    with open(ruta, 'w') as f:
        f.write(codigo)
    return nombre


def convertir_dataset(pares, split, raw_dir=config.NNUNET_RAW, nombre=config.NNUNET_NOMBRE,
                      etiqueta='utero', descripcion='UT-EndoMRI D2, T2FS, máscara de útero'):
    """Arma el dataset en formato nnU-Net v2.

    train + val -> imagesTr/labelsTr (el split en sí se fija después con escribir_splits).
    test        -> imagesTs/labelsTs (labelsTs solo se usa para evaluar).
    La imagen se copia tal cual; la máscara se binariza y se guarda con la geometría de la
    imagen, porque nnU-Net exige que coincidan spacing, origin y direction.
    """
    base = os.path.join(raw_dir, nombre)
    for sub in ('imagesTr', 'labelsTr', 'imagesTs', 'labelsTs'):
        os.makedirs(os.path.join(base, sub), exist_ok=True)

    avisos = []
    grupos = {'Tr': split['train'] + split['val'], 'Ts': split['test']}
    for sufijo, pids in grupos.items():
        for pid in pids:
            img_nii = nib.load(pares[pid]['img'])
            msk_nii = nib.load(pares[pid]['msk'])
            if img_nii.shape != msk_nii.shape:
                raise ValueError(f'{pid}: imagen {img_nii.shape} y máscara {msk_nii.shape}')
            if not np.allclose(img_nii.affine, msk_nii.affine, atol=1e-3):
                avisos.append(pid)

            shutil.copy(pares[pid]['img'], os.path.join(base, f'images{sufijo}', f'{pid}_0000.nii.gz'))

            lbl = (np.asanyarray(msk_nii.dataobj) > 0).astype(np.uint8)
            hdr = img_nii.header.copy()
            hdr.set_data_dtype(np.uint8)
            out = nib.Nifti1Image(lbl, img_nii.affine, hdr)
            out.header.set_slope_inter(1, 0)
            nib.save(out, os.path.join(base, f'labels{sufijo}', f'{pid}.nii.gz'))

    dataset = {
        'channel_names': {'0': 'MRI'},          # MRI -> z-score por imagen
        'labels': {'background': 0, etiqueta: 1},
        'numTraining': len(grupos['Tr']),
        'file_ending': '.nii.gz',
        'name': nombre,
        'description': descripcion,
    }
    with open(os.path.join(base, 'dataset.json'), 'w') as f:
        json.dump(dataset, f, indent=2)

    print(f"{nombre}: {len(grupos['Tr'])} casos de entrenamiento (train + val), "
          f"{len(grupos['Ts'])} de test")
    if avisos:
        print('Máscaras con affine distinto al de la imagen (se usó el de la imagen):', avisos)
    return base


def escribir_splits(split, pre_dir=config.NNUNET_PREPROCESSED, nombre=config.NNUNET_NOMBRE):
    """Fold 0 = el mismo train/val que la UNet. Correr después de plan_and_preprocess."""
    ruta = os.path.join(pre_dir, nombre, 'splits_final.json')
    with open(ruta, 'w') as f:
        json.dump([{'train': list(split['train']), 'val': list(split['val'])}], f, indent=2)
    return ruta


def carpeta_fold(trainer, fold=0, res_dir=config.NNUNET_RESULTS, nombre=config.NNUNET_NOMBRE,
                 plans=config.NNUNET_PLANS, configuracion=config.NNUNET_CONFIG):
    return os.path.join(res_dir, nombre, f'{trainer}__{plans}__{configuracion}', f'fold_{fold}')


def estimar_tiempo(trainer, epocas=config.NNUNET_EPOCAS, ultimas=10, **kw):
    """Lee los logs de entrenamiento y proyecta cuánto falta, con las últimas épocas."""
    logs = sorted(glob.glob(os.path.join(carpeta_fold(trainer, **kw), 'training_log_*.txt')))
    tiempos, ultima = [], -1
    for log in logs:
        with open(log, encoding='utf-8', errors='ignore') as f:
            for linea in f:
                m = re.search(r'Epoch time: ([\d.]+) s', linea)
                if m:
                    tiempos.append(float(m.group(1)))
                m = re.search(r'Epoch (\d+)\s*$', linea)
                if m:
                    ultima = max(ultima, int(m.group(1)))
    if not tiempos:
        print('Todavía no hay épocas terminadas en el log.')
        return None
    seg = float(np.mean(tiempos[-ultimas:]))
    restantes = max(epocas - (ultima + 1), 0)
    print(f'Época actual: {ultima} de {epocas} | {seg:.0f} s/época '
          f'(promedio de las últimas {min(ultimas, len(tiempos))})')
    print(f'Faltan ~{restantes * seg / 3600:.1f} h | total estimado ~{epocas * seg / 3600:.1f} h')
    return seg


def evaluar_predicciones(pred_dir, pids, raw_dir=config.NNUNET_RAW, nombre=config.NNUNET_NOMBRE):
    """Dice, IoU y FP por paciente en el volumen completo, igual que la UNet.

    Predicción y máscara se reorientan a RAS con utils.cargar, así el eje 2 es el axial
    y los falsos positivos se cuentan por corte axial, como en evaluate.metricas.
    """
    filas = []
    for pid in pids:
        pred, _, _ = cargar(os.path.join(pred_dir, f'{pid}.nii.gz'))
        msk, _, _ = cargar(os.path.join(raw_dir, nombre, 'labelsTs', f'{pid}.nii.gz'))
        dice, iou, fp = metricas(pred > 0, msk > 0)
        filas.append({'paciente': pid, 'Dice': round(float(dice), 4),
                      'IoU': round(float(iou), 4), 'FP': fp})
    return pd.DataFrame(filas)
