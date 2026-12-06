# Segmentación de ovarios y endometriomas con nnU-Net: análisis y plan

## 1. Punto de partida (estado actual del repo)
- **Datos:** UT-EndoMRI, subconjunto D2_TCPW (un centro, Philips Ingenia 1.5 T, un solo anotador). En Drive hay 74 de las 82 carpetas.
  - Las máscaras están dibujadas sobre **T2FS**: un archivo `D2-XXX_{ut,ov,...}*.nii.gz` por estructura.
- **Útero:** nnU-Net v2 `Dataset501_UteroT2FS`, `nnUNetPlannerResEncM`, `3d_fullres`, fold 0 fijo (42+9 casos de train/val, 9 de test). Dice de validación **0.7975** con 100 épocas, unas 8.7 h en una T4.
  - La evaluación en test quedó pendiente porque `find_best_configuration` falló: se perdió `/content/nnUNet_preprocessed` al reiniciar la sesión.
- **Ovario:** hay 55 pacientes con T2FS + `_ov` alineados. **En 52 de los 55 la máscara marca un solo ovario** (ver `Segmentación_de_Ovarios_UNet.ipynb`, celda 7). Todavía no se corrió ningún modelo.
- **Endometrioma / quiste:** no se usan en ningún lado. Según el paper, D2 tiene 11–12 pacientes con endometrioma y 17 con quiste.
- **Código que se puede reutilizar:**
  - `src/nnunet_utils.py`: `configurar_entorno`, `instalar_trainer`, `convertir_dataset`, `escribir_splits`, `evaluar_predicciones`, `estimar_tiempo`.
  - `src/data.py`: `buscar_pares`, `dividir`.
  - `src/utils.py`: `cargar`, que reorienta a RAS.
  - `src/evaluate.py`: `metricas`.
  - `src/preprocessing.py`: `mayor_region`.

## 2. Qué hizo el paper (RAovSeg)
**Referencia:** Liang X. et al., "A Multi-Modal Pelvic MRI Dataset for Deep Learning-Based Pelvic Organ Segmentation in Endometriosis", *Scientific Data* 12:1292 (2025). Código: https://github.com/xlianguth/RAovSeg

### 2.1 Datos y tarea
- Segmentan **solo ovario** en **T2FS**. **No entrenan ningún modelo de endometrioma.**
- Usan 38 pacientes de D2. Criterio de inclusión: diagnóstico de endometriosis y T2FS con máscara de ovario. **Excluyen los casos con endometriomas o quistes evidentes.**
- Split: 30 casos para train/val y 8 para test. Una sola partición, sin validación cruzada.
- **Acuerdo entre anotadores en ovario (D1, 7 pacientes):**
  - Dice manual 0.48 ± 0.24 y α de Krippendorff 0.46 (útero: 0.73).
  - Esto pone un **techo realista** a cualquier modelo de ovario.

### 2.2 Preprocesamiento
1. Remuestreo a spacing (0.35, 0.35, 6.0) mm y tamaño 512×512×38.
2. Recorte de intensidades a los percentiles 1–99 y normalización a [0, 1].
3. **"Realce de ovario"** (`preprocess_`, con o1 = 0.22–0.24 y o2 = 0.3). Es un mapeo no monótono:
   - x < o1 → x
   - o1 < x ≤ o2 → 1
   - o2 < x ≤ 0.5 → x
   - x > 0.5 → 1 − x

   La idea es dejar el rango de intensidades del ovario en máximo brillo y apagar las estructuras muy brillantes, como el líquido.
4. Aumentación: traslaciones de ±25 px y rotaciones de ±25°, multiplicando el train por 5.

### 2.3 Arquitectura (2D, cascada de dos etapas)
1. **ResClass:** una ResNet18 2D chica (8 y 16 filtros) clasifica si cada corte tiene ovario. Pérdida BCE, dropout de 0.2 y L2.
2. **AttUSeg:** una Attention U-Net 2D (16→128 filtros) entrenada **solo con cortes que tienen ovario**. Pérdida Focal Tversky con α = 0.8, β = 0.2 y γ = 1.33 (castiga más los falsos negativos).

Optimizador, LR y épocas no se reportan.

### 2.4 Posprocesamiento
Se trabaja en 3D:
1. `binary_closing` con 10 iteraciones y el elemento estructurante en cruz por defecto.
2. Se conserva **solo la componente conexa más grande**, sin tamaño mínimo.

### 2.5 Resultados (Dice 3D, 8 pacientes de test)
| Configuración | Dice |
|---|---|
| Prepro + AttUSeg (sin clasificador de cortes) | 0.013 |
| Prepro + ResClass + AttUSeg | 0.235 |
| **RAovSeg completo (+ posproceso)** | **0.290** |
| **nnU-Net 3d_fullres (default)** | **0.272** |
| Prepro RAovSeg + nnU-Net | 0.267 |
| Prepro RAovSeg + nnU-Net + posproceso RAovSeg | 0.200 |

### 2.6 Qué se puede aprender para nuestro caso
- **nnU-Net "de fábrica" ya rinde casi lo mismo que RAovSeg** (0.272 contra 0.290, con n = 8 y sin test estadístico). La diferencia no es concluyente.
- **Su preprocesamiento y su posprocesamiento *empeoran* nnU-Net.** El realce no lineal choca con la normalización z-score de nnU-Net, y la componente más grande borra ovarios bien detectados. Coincide con lo que ya anotamos en la celda 29 del notebook de ovarios.
- Lo que más los ayudó fue **descartar cortes sin ovario**, porque los falsos positivos (sobre todo en el intestino) eran el problema principal.
  - nnU-Net ya lo compensa en parte: muestrea parches con foreground y ve contexto 3D.
  - El equivalente para nnU-Net es **restringir el área de búsqueda (ROI pélvica) o filtrar los falsos positivos en el posproceso**, no clasificar cortes.
- La arquitectura no es lo determinante. Pesan más **la calidad y la consistencia de las etiquetas** y **el manejo de falsos positivos**.
- Ellos no resolvieron endometrioma. **Ahí no hay benchmark previo con este dataset.**

## 3. Problemas específicos que hay que resolver antes de entrenar
1. **Máscaras con un solo ovario (52/55).** Si se entrena así, el ovario no marcado cuenta como fondo: el modelo recibe señales contradictorias y cada acierto en el ovario contralateral se cuenta como falso positivo en la evaluación.
   - Hay que entender el criterio del anotador. ¿Marca solo el ovario afectado? ¿Solo el visible?
2. **Pocos endometriomas** (unos 11–12 pacientes en D2), con volúmenes chicos y muy variables. La mayoría de los pacientes no tiene endometrioma, y en ellos el Dice queda indefinido.
3. **Relación espacial ovario ↔ endometrioma ↔ quiste.** No sabemos si las máscaras están anidadas (endometrioma ⊂ ovario), si se tocan o si se pisan. Eso define si conviene entrenar multiclase o por regiones.
4. **Secuencia:** el endometrioma se ve típicamente **hiperintenso en T1FS**, pero D2 está anotado sobre la grilla de T2FS. T1FS tiene otra geometría (unos 88 cortes contra unos 49), así que usar las dos secuencias como canales obliga a remuestrear T1FS a la grilla de T2FS.
5. **Anisotropía:** el spacing es de unos 6 mm × 0.68 × 0.68 mm. Una configuración `2d` puede competir con `3d_fullres` y es mucho más barata en Colab.
6. **Cómputo:** con `3d_fullres` (ResEnc M) son unas 8.7 h por cada 100 épocas en una T4. Validación cruzada de 5 folds en 3D no entra. Además, `nnUNet_preprocessed` tiene que vivir en Drive o regenerarse en cada sesión.

## 4. Plan de trabajo

### Fase 0: Auditoría de datos (en un notebook nuevo, sin GPU)
Para cada paciente de D2, armar una tabla con:
- **Qué máscaras tiene:** `ut`, `ov`, endometrioma, quiste. Primero hay que confirmar los sufijos reales en Drive (por ejemplo `_em`, `_cy`, `_r1`).
- **Geometría:** si cada máscara coincide en shape y affine con T2FS. Lo mismo para T1FS (¿qué tan distinto es el FOV?).
- **Ovario:** número de componentes, lado (izquierdo o derecho respecto al **centro del útero**, no al centro de la imagen) y volumen en cc.
- **Superposiciones:** ov∩em, ov∩cy y em∩cy, en porcentaje del volumen de la lesión.
- **Endometrioma:** volumen y número de lesiones.
- **Visualización:** mirar 5–10 casos donde falte el ovario contralateral y ver si es visible en la imagen.

**Salida:** una tabla CSV en Drive y las decisiones D1–D4 de la sección 6.

### Fase 1: Línea base de ovario (binaria, T2FS)
- `Dataset502_OvarioT2FS`. Se reutiliza `convertir_dataset` parametrizando el sufijo `_ov` y el nombre de la etiqueta.
- El split es por paciente, y **los 9 pacientes de test del útero se mantienen en test** cuando tengan ovario. Así se evita fuga de información entre tareas.
- Se entrena `2d` y `3d_fullres` (ResEnc M) con el trainer de 100 épocas y fold 0.
- Referencia externa: Dice de unos 0.27 (nnU-Net del paper, con otro split) y techo de unos 0.48 (acuerdo entre anotadores).

### Fase 2: Tratar las etiquetas incompletas del ovario
Hay que comparar en validación:
- **A. Tal como está.** Línea base.
- **B. Ignore label de nnU-Net v2.** Se agrega la etiqueta `"ignore"` en `dataset.json` y se pinta como ignore la **hemipelvis contralateral** al ovario marcado, partiendo por el plano medio del útero (hay máscara `_ut`). La pérdida no castiga lo que el modelo prediga ahí.
- **C. Evaluación consciente del lado.** Las métricas se calculan solo en la hemipelvis anotada. Esto se aplica siempre que A o B se reporten, para que la comparación sea justa.

### Fase 3: Multiclase ovario + endometrioma (+ útero como contexto)
- `Dataset503`, con etiquetas `background`, `utero`, `ovario`, `endometrioma` (y `quiste` si la auditoría muestra que es útil).
  - El útero da contexto anatómico y hay muchas máscaras disponibles: ayuda a ubicar los ovarios.
- Si la auditoría confirma **endometrioma ⊂ ovario**, conviene usar **entrenamiento por regiones** de nnU-Net (`regions_class_order`), con las regiones `ovario_completo = ov ∪ em` y `endometrioma = em`. Esto respeta la jerarquía.
- Endometrioma solo tiene unos 12 casos positivos. Hay que asegurar que el split los reparta entre train, val y test (estratificar) y aceptar que las métricas de test van a tener mucha varianza.
- Opción para más adelante: sumar endometriomas de D1 (40 casos, multicéntrico, varios anotadores y anotado en T1FS). Implica cambio de dominio y de secuencia, así que solo se evalúa si D2 se queda corto.

### Fase 4: Entrada multicanal (T2FS + T1FS)
- T1FS se remuestrea a la grilla de T2FS usando los affines (misma sesión, así que no hace falta registro deformable). Se hace con SimpleITK `Resample`, interpolación lineal.
- `channel_names = {"0": "T2FS", "1": "T1FS"}`, con normalización z-score por canal (la que nnU-Net usa por defecto para MRI).
- Antes hay que revisar visualmente la alineación en 5 casos. Si está mal, se descarta esta fase.
- Hipótesis: mejora sobre todo endometrioma (hiperintenso en T1FS), y menos ovario.

### Fase 5: Preprocesamientos opcionales (solo si sobra tiempo)
- **Recorte a ROI pélvica**, tomando el bounding box del útero (GT o predicción del Dataset501) más un margen de unos 5–6 cm. Es el equivalente nnU-Net del filtro de cortes de RAovSeg y reduce falsos positivos en el intestino.
- **Corrección de bias N4:** prioridad baja, porque es un solo escáner.
- **Realce RAovSeg:** **no** se recomienda, porque en el paper empeoró nnU-Net (0.272 → 0.267).

### Fase 6: Posprocesamiento (siempre elegido en validación, nunca en test)
Las variantes se comparan sobre las predicciones de validación:
1. Ninguno.
2. El automático de nnU-Net (`find_best_configuration` + `apply_postprocessing`, que decide para cada clase si conservar la componente más grande).
3. Eliminar componentes por debajo de un volumen mínimo, con el umbral ajustado en validación.
4. **Conservar como máximo 2 componentes de ovario** (bilateral) en lugar de 1.
5. **Restricción anatómica:** descartar componentes de ovario o endometrioma a más de X mm del útero predicho.
6. **Coherencia jerárquica:** endometrioma solo dentro del ovario predicho o pegado a él.
   - Si un paciente no tiene endometrioma después del filtrado, se reporta "sin endometrioma", que sirve para la detección a nivel paciente.
7. La variante de RAovSeg (closing de 10 iteraciones + componente más grande) se incluye solo como control. Se espera que empeore.

## 5. Protocolo de evaluación
- **Métricas por paciente** (media ± DE y mediana): Dice, IoU, **HD95** y **ASSD** (hoy no están implementadas; hay que agregarlas en un módulo nuevo, sin tocar notebooks), y error de volumen en cc.
- **Endometrioma:**
  - Dice solo en pacientes con GT positivo.
  - Detección a nivel paciente: sensibilidad y especificidad de "tiene endometrioma".
  - Detección a nivel lesión: una lesión cuenta como detectada si tiene IoU > 0.1 o el centroide cae dentro.
- **Ovario:** métricas en las dos versiones, volumen completo y hemipelvis anotada (Fase 2C).
- **Falsos positivos:** número de componentes falsas y cortes con falsos positivos (reutilizar la idea de `metricas`).
- **Comparación:** siempre contra la misma partición de test. Con n chico, reportar diferencias por paciente (Wilcoxon pareado) y no solo la media.
- **Robustez:** si el tiempo lo permite, validación cruzada de 5 folds **solo con `2d`**, que es barato, para estimar la varianza.

## 6. Decisiones abiertas (salen de la auditoría)
| # | Decisión | Opciones | Depende de |
|---|---|---|---|
| D1 | Cómo tratar los ovarios no marcados | tal cual / ignore label / evaluación por lado | criterio del anotador (Fase 0) |
| D2 | Formulación ov + em | multiclase / por regiones / dos modelos separados | superposición ov∩em |
| D3 | Incluir quistes | etiqueta propia / fusionar con ovario / ignorar | superposición y frecuencia |
| D4 | Entrada | T2FS / T2FS + T1FS | alineación T1FS↔T2FS |
| D5 | Configuración | 2d / 3d_fullres | Fase 1 (Dice contra tiempo) |
| D6 | Sumar D1 | sí / no | número de endometriomas en D2 |

## 7. Aspectos prácticos (Colab)
- Guardar `nnUNet_preprocessed` en Drive o regenerarlo al principio de cada sesión. Esto evita el error que cortó el Dataset501.
- Un notebook nuevo por dataset (por ejemplo `nnUNet_Ovario.ipynb`). Los notebooks actuales no se tocan.
- Orden sugerido por costo y beneficio: Fase 0 → Fase 1 (2d) → Fase 2 → Fase 3 (2d) → Fase 1/3 en 3d_fullres con la mejor variante → Fase 4 → Fase 6 → evaluación final en test, **una sola vez**.
- Primero conviene cerrar la evaluación en test del útero (Dataset501), porque su predicción se usa en el ROI y en el posprocesamiento anatómico.

## 8. Referencias
- Liang X. et al. *Scientific Data* 12:1292 (2025). doi:10.1038/s41597-025-05623-3. PMC12290000.
- RAovSeg: https://github.com/xlianguth/RAovSeg (`RAovSeg_tools.py`: `preprocess_`, `postprocess_`).
- nnU-Net v2: documentación sobre *ignore label* y *region-based training* (`documentation/ignore_label.md`, `documentation/region_based_training.md`).
