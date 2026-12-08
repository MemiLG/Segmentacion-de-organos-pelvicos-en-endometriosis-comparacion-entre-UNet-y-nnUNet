"""Loop de entrenamiento y validación, con checkpoint al mejor Dice de validación
y early stopping opcional (apagado por defecto: paciencia=None)."""
import json
import time

import torch

from . import config
from .evaluate import evaluar
from .model import criterio
from .utils import obtener_device


def entrenar(model, train_dl, val_dl, epocas=config.EPOCAS, lr=config.LR, guardar_en=None,
             device=None, umbral=config.UMBRAL, paciencia=None, min_delta=0.0):
    """paciencia: épocas seguidas sin mejorar el Dice de val antes de cortar (None = sin corte).
    min_delta: mejora mínima del Dice de val para contar como mejora (0.0 = comportamiento original)."""
    device = device or obtener_device()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    #sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', factor=0.5, patience=5)  #NUEVA LINEA SCHEDULER
    hist = {'train_loss': [], 'val_loss': [], 'val_dice': []}; mejor = -1; sin_mejora = 0
    for ep in range(1, epocas + 1):
        model.train(); tot = 0.0; n = 0; t0 = time.time()
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = criterio(model(x), y)
            loss.backward(); opt.step()
            tot += loss.item() * len(x); n += len(x)
        vl, vd = evaluar(model, val_dl, device, umbral)
        #sched.step(vd)  # NUEVA LINEA SCHEDULER
        hist['train_loss'].append(tot / n); hist['val_loss'].append(vl); hist['val_dice'].append(vd)
        if vd > mejor + min_delta:
            mejor = vd; sin_mejora = 0
            if guardar_en:
                torch.save(model.state_dict(), guardar_en)
        else:
            sin_mejora += 1
        print(f"Época {ep:3d} | train {tot/n:.4f} | val {vl:.4f} | Dice val {vd:.4f} | {time.time()-t0:.0f}s")
        if paciencia is not None and sin_mejora >= paciencia:
            print(f"Early stopping en época {ep} (mejor Dice val {mejor:.4f})")
            break
    return hist


def guardar_historial(hist, ruta):
    with open(ruta, 'w') as f:
        json.dump(hist, f)
