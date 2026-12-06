"""Carga del dataset, división train/val/test y DataLoaders."""
import glob
import json
import os
import random

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from . import config
from .preprocessing import aumentar


def buscar_pares(d2_dir=config.D2_DIR, estructura='ut'):
    """Pacientes con T2FS + máscara del mismo tamaño ('ut' = útero, 'ov' = ovario)."""
    pares, descartados = {}, []
    for p in sorted(os.listdir(d2_dir)):
        carpeta = os.path.join(d2_dir, p)
        img = os.path.join(carpeta, f'{p}_T2FS.nii.gz')
        msk = sorted(glob.glob(os.path.join(carpeta, f'{p}_{estructura}*.nii.gz')))
        if os.path.exists(img) and msk:
            if nib.load(img).shape == nib.load(msk[0]).shape:
                pares[p] = {'img': img, 'msk': msk[0]}
            else:
                descartados.append(p)
    return pares, descartados


def dividir(pares, seed=config.SEED, frac_train=config.FRAC_TRAIN, frac_val=config.FRAC_VAL,
            out_dir=None):
    """División por paciente. Si se pasa out_dir, guarda split.json."""
    ids = sorted(pares)
    random.Random(seed).shuffle(ids)
    n = len(ids); n_tr = round(frac_train * n); n_va = round(frac_val * n)
    split = {'train': ids[:n_tr], 'val': ids[n_tr:n_tr + n_va], 'test': ids[n_tr + n_va:]}
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, 'split.json'), 'w') as f:
            json.dump(split, f, indent=2)
    return split


def leer_split_json(out_dir=config.OUT_DIR):
    with open(os.path.join(out_dir, 'split.json')) as f:
        return json.load(f)


def cargar_split(nombre, out_dir=config.OUT_DIR):
    return [np.load(os.path.join(out_dir, f'{k}_{nombre}.npy')) for k in 'XYP']


class CortesDataset(Dataset):
    def __init__(self, X, Y, aumentar=False, rot_max=config.ROT_MAX,
                 brillo=config.BRILLO, contraste=config.CONTRASTE):
        self.X, self.Y, self.aumentar = torch.from_numpy(X), torch.from_numpy(Y), aumentar
        self.rot_max, self.brillo, self.contraste = rot_max, brillo, contraste

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        x, y = self.X[i].clone(), self.Y[i].clone()
        if self.aumentar:
            x, y = aumentar(x, y, self.rot_max, self.brillo, self.contraste)
        return x, y


def crear_dataloaders(Xtr, Ytr, Xva, Yva, batch=config.BATCH, num_workers=2):
    train_dl = DataLoader(CortesDataset(Xtr, Ytr, aumentar=True), batch_size=batch, shuffle=True,
                          num_workers=num_workers, drop_last=True)
    val_dl = DataLoader(CortesDataset(Xva, Yva), batch_size=batch, num_workers=num_workers)
    return train_dl, val_dl
