# nnU-Net para ovario: cambios y explicación del notebook nuevo

Este documento resume los cambios de esta sesión: un notebook nuevo para segmentar ovario con nnU-Net y algunos ajustes chicos en `src/`. También junta las consideraciones sobre los datos, la metodología de nnU-Net y la ejecución en Colab (L4).

Documentos relacionados:
- [plan_ovarios_endometriomas_nnunet.md](plan_ovarios_endometriomas_nnunet.md): el plan general (paper de referencia, fases y decisiones abiertas).
- [flujo_vscode_colab.md](flujo_vscode_colab.md): cómo se pasa el código de VS Code a Colab.

---

## 1. Resumen de cambios

| Archivo | Cambio |
|---|---|
| `notebooks/nnUNet_ResEncM_Ovario.ipynb` | **Nuevo.** nnU-Net ResEnc M para ovario (Dataset502), configuraciones `2d` y `3d_fullres`, 100 épocas cada una, con carpetas de salida propias. |
| `src/config.py` | Constantes nuevas: `OUT_DIR_OV`, `NNUNET_OV_ID = 502`, `NNUNET_OV_NOMBRE = 'Dataset502_OvarioT2FS'`, `NNUNET_OV_OUT_DIR`, `NNUNET_OV_RESULTS`. No se modificó ninguna de las que ya estaban. |
| `src/data.py` | `buscar_pares(d2_dir, estructura='ut')` busca la máscara `_{estructura}*` (`'ov'` para ovario). Ahora ordena los archivos (`sorted`) para que la elección no dependa del orden del disco. |
| `src/nnunet_utils.py` | `convertir_dataset(..., etiqueta='utero', descripcion=...)` sirve para cualquier estructura. `configurar_entorno(..., compilar=False)` permite activar `torch.compile`. |

Los notebooks que ya existían **no se modificaron**.

> ⚠️ Colab clona el repo desde GitHub. **Hasta que se haga push de `src/` y del notebook nuevo, Colab no los ve.**

### ¿Afecta a los otros notebooks?
En la práctica, no:

| Notebook | Qué usa de lo modificado | Efecto |
|---|---|---|
| `nnUNet_ResEncM_Utero.ipynb` | `configurar_entorno()`, `buscar_pares(config.D2_DIR)`, `convertir_dataset(pares, split)` | Ninguno. Sin los parámetros nuevos se comportan igual que antes (compile apagado, `_ut`, etiqueta `utero`). |
| `Detección_de_Endometriosis.ipynb` | `buscar_pares(config.D2_DIR)` | Ninguno. |
| `Segmentación_de_Ovarios_UNet.ipynb` | No importa `src/` | Ninguno. |

**Único caso a revisar:** el `sorted` en `buscar_pares` solo cambia algo si un paciente tiene **más de un archivo** `_ut*` (o `_ov*`). Para confirmarlo en Colab (solo lee):

```python
import os, glob
from src import config
for est in ('ut', 'ov'):
    multiples = {p: [os.path.basename(f) for f in glob.glob(os.path.join(config.D2_DIR, p, f'{p}_{est}*.nii.gz'))]
                 for p in sorted(os.listdir(config.D2_DIR))}
    print(est, {p: fs for p, fs in multiples.items() if len(fs) > 1} or 'un solo archivo por paciente')
```

---

## 2. Consideraciones sobre los datos

- **Las máscaras están dibujadas sobre T2FS.** En D2 hay máscaras de útero (`_ut`) y de ovario (`_ov`). Según el paper también hay de endometrioma (~11–12 pacientes) y de quiste (~17), pero todavía no se usan y hay que confirmar sus sufijos en Drive.
- **Hay 55 pacientes con T2FS + `_ov` del mismo tamaño.** El notebook de ovario los usa **todos**: el conteo de ovarios (celda 8 de la UNet) es solo un control y no filtra a nadie.
- **En 52 de 55 pacientes la máscara marca un solo ovario.** Consecuencias:
  - El ovario no marcado cuenta como fondo. El modelo recibe señales contradictorias, y si lo encuentra se cuenta como falso positivo.
  - "Una región" no garantiza "un ovario": un ovario partido puede dar 2 regiones.
  - El control de lado de la UNet de ovario (celda 10) compara contra el centro de la imagen, no contra el útero.
  - Posible solución a futuro (Fase 2 del plan): la *ignore label* de nnU-Net en la hemipelvis no marcada, o medir solo en el lado anotado.
- **Techo esperable.** En el paper, dos anotadores coinciden en ovario con un Dice de ~0,48. nnU-Net 3d_fullres sacó 0,272 y RAovSeg 0,290, con otro split y 8 pacientes de test.
- **El útero no es un buen ancla para "mayor región" en ovario.** La UNet de ovario ya anotó que la región más grande no siempre es la correcta. En el notebook nuevo, el posprocesamiento lo decide nnU-Net en validación.

---

## 3. El notebook nuevo: `nnUNet_ResEncM_Ovario.ipynb`

### Carpetas (en Drive, dentro de `UT-EndoMRI/`)

| Qué | Dónde |
|---|---|
| Modelos, checkpoints, validación, `inference_information.json`, predicciones de test | `nnUNet_ovario/nnUNet_results/` |
| `split.json`, tablas CSV y figuras | `nnUNet_ovario/` |
| Dataset de nnU-Net | `Dataset502_OvarioT2FS` (el útero es el 501) |

`nnUNet_raw` y `nnUNet_preprocessed` siguen en `/content`, que es el disco local de Colab y se borra al reiniciar.

### Secciones

| # | Sección | Qué hace |
|---|---|---|
| — | Metodología | Tabla de qué se sigue de nnU-Net y qué se cambia (ver punto 4). |
| 1 | Entorno (L4) | Monta Drive, instala nnU-Net y llama a `configurar_entorno(res=NNUNET_OV_RESULTS, compilar=True)`, que devuelve `N_PROC` (cantidad de CPU). Muestra GPU, VRAM y CPU, y avisa si no es una L4. Instala el trainer de **100 épocas** y verifica que sea ese (`assert`). |
| 2 | Pacientes | `buscar_pares(..., estructura='ov')`. Si existe, usa el `split.json` de la UNet de ovario; si no, arma la misma división (70/15/15, semilla 42). Guarda una copia en `nnUNet_ovario/`. |
| 3 | Control de ovarios | Regiones por máscara y su distribución en train/val/test. |
| 4 | Conversión | `convertir_dataset(..., etiqueta='ovario')` y una figura para controlar la alineación. |
| 5 | Plan & preprocess | `-c 2d 3d_fullres -np N_PROC N_PROC`, planner ResEnc M. Muestra el patch, el batch y el spacing de cada configuración y escribe `splits_final.json`. |
| 6 | Entrenamiento | Primero `2d` y después `3d_fullres`, siempre con `--c --npz`. Detalles en el punto 5. |
| 7 | Tiempo y validación | `estimar_tiempo`, `progress.png` y una tabla de Dice de validación por paciente y configuración. |
| 8 | Selección | `find_best_configuration` compara `2d`, `3d_fullres` y su ensamble y decide el posprocesamiento. Lee `inference_information.json`. |
| 9 | Predicción en test | Predice test con las dos configuraciones (`--save_probabilities`), arma el ensamble y aplica el posprocesamiento al **modelo elegido**. |
| 10 | Evaluación | **Tabla principal:** el modelo elegido, sin y con posproceso, más regiones reales y predichas. **Tabla secundaria (solo informativa):** 2d, 3d y ensamble por separado. |
| 11 | Comparación con la UNet | Usa `procesado_T2FS_ov/evaluacion_volumen_completo_ov_base.csv` si existe; si no, avisa y sigue. |
| 12 | Figuras | 3 pacientes de test: T2FS, máscara real, 2d, 3d, ensamble y el modelo elegido con posproceso. |
| 13 | Conclusiones | Plantilla para completar. |

### Archivos de salida (`nnUNet_ovario/`)
- `split.json`
- `evaluacion_nnunet_ovario.csv`: el modelo elegido.
- `evaluacion_nnunet_ovario_por_config.csv`: informativa.
- `comparacion_unet_vs_nnunet_ovario.csv`: solo si ya corrió la UNet de ovario.
- `predicciones_test_nnunet_ovario.png`

---

## 4. Metodología nnU-Net: qué se respeta y qué no

| Paso | nnU-Net estándar | Este notebook | Motivo |
|---|---|---|---|
| Formato y verificación | `dataset.json`, `--verify_dataset_integrity` | igual | |
| Test fuera del planning | `imagesTs` no entra en el fingerprint | igual | |
| Planner | automático (preset ResEnc M) | igual; **batch y patch no se tocan** | cambiarlos a mano se aparta del método |
| Configuraciones | `2d`, `3d_fullres` (+ `3d_lowres`/cascade si corresponde) | `2d` y `3d_fullres` | con volúmenes de ~36×359×359 nnU-Net no arma `3d_lowres` |
| Validación cruzada | 5 folds | **1 fold** (`splits_final.json` = train/val de la UNet) | tiempo de GPU y comparación con la UNet |
| Épocas | 1000 | **100, fijas** (mismo trainer que el útero) | tiempo de GPU y comparación con el útero |
| Selección | `find_best_configuration` (incluye ensamble) | igual, sobre el fold 0 | |
| Posprocesamiento | lo decide `find_best_configuration` en validación | igual | |
| Inferencia | sliding window + mirroring, ensamble si gana | igual | |

**Para leer los resultados:** con un solo fold, la elección del modelo y del posprocesamiento sale de ~8 pacientes de validación, así que una diferencia chica no es concluyente. El resultado oficial es el del modelo elegido en validación. Las otras configuraciones evaluadas en test son solo informativas: elegir mirando el test sería hacer trampa.

---

## 5. Riesgos que se corrigieron respecto de la primera versión

1. **Retomar podía pisar el progreso.** Antes había que poner `RETOMAR = True`; si se olvidaba, nnU-Net arrancaba de cero y sobrescribía los checkpoints. Ahora siempre se usa `--c`: si no hay checkpoint, nnU-Net avisa ("Cannot continue training ... Starting a new training...") y empieza de cero. **Para retomar después de un corte alcanza con volver a correr las celdas 1 a 6.**
2. **Split silencioso.** Si faltaba `splits_final.json`, nnU-Net armaba un 5-fold al azar sin avisar. Ahora un `assert` verifica que exista y coincida con el split antes de entrenar.
3. **Cambios entre versiones de nnU-Net.** `pip install nnunetv2` instala la última versión, que cambió algunos nombres:
   - posprocesamiento `postprocessing.pkl` → `postprocessing.json`;
   - flag `-pp_pkl_file` → `-pp_file`;
   - checkpoint `checkpoint_final.pth` → `checkpoint_final.safetensors`.

   El notebook toma la ruta del posprocesamiento de `inference_information.json`, detecta el flag con `nnUNetv2_apply_postprocessing -h` y acepta las dos extensiones del checkpoint.
4. **Modelos ya entrenados.** Si una configuración tiene `checkpoint_final`, no se vuelve a entrenar. Si le faltan los `.npz` de validación (los necesita el ensamble), se corre solo `--val --npz`.

---

## 6. Ejecución en Colab (L4)

- **Referencia de tiempo:** el útero (`3d_fullres`, 100 épocas) tardó **314 s/época ≈ 8,7 h en la L4**. El ovario en `3d_fullres` debería tardar algo parecido, más el tiempo de `2d` (medirlo con `estimar_tiempo` después de ~5 épocas).
- **Posible cuello de botella:** 314 s para 250 iteraciones es lento para una L4. Sugiere que la aumentación de datos (en CPU) es el límite. Por eso:
  - todos los `-np` / `-npp` / `-nps` usan `N_PROC` (todas las CPU) en lugar de 2;
  - se activa `torch.compile` (`compilar=True`), que es el default de nnU-Net. Las primeras épocas son más lentas porque compila. **Si da error, pasar `compilar=False`.**
  - Para confirmarlo, mirar `!nvidia-smi` durante el entrenamiento: si la GPU está seguido por debajo de ~50%, el límite es la CPU.
- `--npz` guarda en Drive las probabilidades de validación (unos cientos de MB).
- Las predicciones de test se corren **una sola vez**, con los modelos finales.

### Retomar en otra sesión (vale para el útero y para el ovario)
Los modelos están en Drive (`nnUNet_results`) y nnU-Net los encuentra por la variable de entorno. **No se cargan a mano.** Lo que se pierde al reiniciar es `/content/nnUNet_raw` y `/content/nnUNet_preprocessed`. Por eso, en cada sesión:

1. Correr el entorno (clone, Drive, `configurar_entorno`, instalación del trainer).
2. Correr pacientes + conversión (rearma `nnUNet_raw`).
3. Correr plan & preprocess + `escribir_splits` (rearma `nnUNet_preprocessed` y el split).
4. Seguir desde donde se había quedado. En el notebook de ovario, la celda de entrenamiento saltea lo que ya terminó.

En el **útero** (`nnUNet_ResEncM_Utero.ipynb`), la celda 16 falló justamente porque faltaba `nnUNet_preprocessed`. Para retomarlo **sin reentrenar**: correr las celdas 1, 3, 5, 7, 9 y 10. En lugar de la 12, correr solo `TRAINER = nnunet_utils.instalar_trainer()`, y después seguir con la 14 y de la 16 en adelante.

---

## 7. Pendientes

- [ ] Push de `src/` y del notebook nuevo a GitHub.
- [ ] Correr en Colab el control de archivos múltiples `_ut*` / `_ov*` (punto 1).
- [ ] Ejecutar el notebook de ovario y confirmar:
  1. `plan_and_preprocess` lista `2d` y `3d_fullres`;
  2. aparecen `fold_0/validation/*.npz` en las dos configuraciones;
  3. existe `inference_information.json` con el modelo elegido;
  4. las tablas de test quedan en `nnUNet_ovario/`.
- [ ] Completar las conclusiones del notebook: modelo elegido, Dice contra la UNet y contra el paper, cuántos FP vienen del ovario no marcado y tiempos.
- [ ] Siguientes pasos del plan: auditoría de máscaras (endometrioma/quiste), tratamiento del ovario no marcado y modelo multiclase.
