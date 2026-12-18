# MonoScan 3D

Escáner 3D **estereoscópico monocular secuencial** para **Linux (V4L2)** con **una sola webcam**. El objeto y un **tablero de ajedrez** (10×7 cuadrados, cuadrado de 24 mm) permanecen quietos; la cámara se mueve lateralmente entre dos fotos **A** y **B**. El tablero se detecta en cada foto y da la **pose relativa**, la **escala métrica (mm)** y el **sistema de coordenadas común** para fusionar varios pares. La salida es una **nube de puntos RGB en milímetros** (no se realiza reconstrucción de superficie/mallado).

## Técnica

1. **Calibración intrínseca** (una vez por cámara/configuración): fotos del tablero → `cv2.fisheye.calibrate` (4 coeficientes) → `K`, `D`, `new_K` (`balance=0`, sin bordes negros), RMS y cobertura de bordes. La calibración se guarda en `calibration.npz` y se reutiliza.
2. **Captura A/B**: en cada foto se corrige la distorsión, se detecta el tablero y `solvePnP` obtiene `(R_A,t_A)` y `(R_B,t_B)` respecto al tablero. De ahí salen `R_rel`, `t_rel`, baseline en mm y el marco del tablero.
3. **Profundidad**: `stereoRectify` → `StereoSGBM` + consistencia izquierda-derecha → `reprojectImageTo3D` (`Z = f·B/d`).
4. **Nube**: se excluye el tablero con máscara proyectada, se filtra profundidad (`0.30–1.45 × d_tab`), se asigna color RGB, se transforma al marco del tablero y se fusionan todos los pares.
5. **Limpieza no destructiva** en la app: plano del tablero (pared/piso), planos perpendiculares (mesa/pared), RANSAC genérico, outliers (Open3D), voxel y caja 3D opcionales, con deshacer/restaurar.
6. **Visualización/exportación**: **Open3D embebido en la app por defecto** (rotar con arrastre, zoom con rueda, botón vista inicial/guardar PNG), vista Z arriba, Open3D externo/CloudCompare opcionales, PLY/OBJ/XYZ/ASC y métricas JSON. La app puede **abrir sesiones guardadas** (carpeta con pares + calibración) y reconstruirlas para limpiarlas; incluye un restaurador que lista sesiones y calibraciones por fecha/hora.

## Hardware requerido

- PC Linux con Python 3.10+ (probado con Python 3.14).
- Webcam V4L2 (`/dev/video0`, etc.); puede cambiarse entre la cámara integrada del equipo y una webcam USB externa.
- Tablero impreso **10×7 cuadrados** con lado de **24 mm** (9×6 esquinas internas), papel mate sobre soporte rígido/plano; patrones incluidos `tablero_10x7.png` y `tablero_9x6.png` (medir el lado real tras imprimir).
- Objeto estático texturado, iluminación difusa estable. No requiere riel, base giratoria ni segunda cámara.

## Software y librerías

Python 3, Tkinter, OpenCV 4.14 (`opencv-python-headless`), NumPy, Pillow, **Open3D 0.20 (visor embebido por defecto)**. Opcional: CloudCompare. Detalle en `requirements.txt`.

## Instalación y ejecución

```bash
cd MonoScan3D_v4
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
./iniciar.sh
# alternativa: .venv/bin/python main.py
```

Si la cámara no abre, verifica permisos del grupo `video`:
```bash
sudo usermod -aG video "$USER"
```
Calibración opcional por consola:
```bash
.venv/bin/python calibrate.py calib_fotos/ --model fisheye --cols 9 --rows 6 --square-mm 24 --out calibration.npz
```

## Uso de la interfaz

1. **1. Cámara y bloqueo**: elige cámara V4L2 (`Actualizar`, `Usar cámara integrada`, `Usar webcam conectada`) → **Conectar** → **Aplicar y bloquear** (exposición/enfoque manuales V4L2; se muestran los estados del controlador).
2. **2. Calibración**: modelo **Ojo de pez**, tablero **10×7 (9×6 esquinas)**, cuadrado **24 mm**; captura 20–30 fotos variadas cubriendo bordes → **Calcular y aplicar** → **Guardar evidencia**.
3. **3. Captura por pares**: objeto, tablero y fondo quietos; **Capturar A**; desplaza solo la cámara lateralmente 3–5 cm (5–10 % de la distancia); **Capturar B**. Repite para varios pares/ángulos manteniendo todo fijo. **RECONSTRUIR TODO** fusiona.
4. **Abrir sesión guardada** (barra superior): abre el **Restaurador de sesiones y calibraciones** que escanea `sesiones/` y `calibraciones/` del repositorio (sesiones de intentos y calibraciones guardadas) y las lista por fecha/hora (más reciente primero). Al abrir una sesión con pares `par_XX_A/B` valida los pares con su calibración (o busca automáticamente la más reciente compatible) y reconstruye para aplicar filtros. También permite cargar una calibración directamente o examinar cualquier carpeta exportada.
5. **4. Resultados**:
   - Visor por defecto: **Open3D embebido** en la pestaña (render GPU/Vulkan, sin Matplotlib); botones **Vista inicial**, **Zoom ±**, **Guardar vista PNG**. Opcionales: **Abrir en Open3D externo**, **Abrir en CloudCompare**, **Guardar nube (.ply/.obj/.xyz)**, **Exportar resultados completos**.
   - Panel **Limpieza de nube (no destructiva)**:
     - **Quitar pared/piso (plano tablero)**: elimina `|z_board| ≤ tol` (por defecto 8 mm).
     - **Quitar mesa/planos perpendiculares**: RANSAC con normal perpendicular al tablero (`tol=8 mm`, `máx=2 planos`, `ángulo=15°`).
     - **Quitar plano grande (RANSAC)** genérico.
     - **Quitar puntos dispersos**: Statistical/Radius Outlier Removal (Open3D, `vecinos=20`, `desv=2.0`).
     - **Quitar color similar (RGB)**: elimina puntos cercanos a un color objetivo (R,G,B y tolerancia; botón **Elegir color…**), por ejemplo para quitar una mesa café o fondo de color dominante; reversible.
     - **Aplicar voxel** (`voxel mm`), **Recorte rectangular (dibujar en visor)**: activa el modo selección en el visor Open3D; arrastra un rectángulo sobre la nube y conserva solo los puntos cuya proyección en perspectiva cae dentro de ese rectángulo (según la vista actual). Botón **Cancelar selección**/ESC para salir; también está **Caja numérica…** como respaldo.
     - **Limpieza recomendada** (F1 + F2 + F4), **Deshacer filtro**, **Restaurar original**.
   - Vista inicial corregida (**Z arriba**, objeto de pie), selector de puntos en pantalla (`Rápida/Media/Alta/Completa`, solo visual).
6. **5. Diagnóstico**: overlay del tablero y mapa de profundidad.

**Exportación**: `nube.ply` (nube actual limpia, Z arriba), `nube_completa.ply` (original sin filtros), `nube_marco_tablero.ply` (marco tablero), imágenes A/B de cada par, `profundidad.npy/.png`, `tablero_overlay.png`, `vista_3d.png`, `metricas.json` (incluye `filtros_aplicados` y `R_vista`) y `calibracion.npz`.

## Estructura del repositorio

```text
MonoScan3D_v4/
├── main.py                 # interfaz, cámara V4L2, sesión, filtros, resultados, exportación
├── camera_controls.py      # bloqueo/lectura de controles V4L2 y enumeración de cámaras
├── embedded_viewer.py      # visor Open3D embebido en Tkinter (OffscreenRenderer)
├── session_browser.py      # restaurador de sesiones/calibraciones por fecha y hora
├── calibration.py          # calibración fisheye/pinhole, mapas, guardado/carga npz
├── calibration_wizard.py   # asistente de calibración en la interfaz
├── board.py                # detección de tablero, solvePnP, pose relativa, máscara
├── reconstruction.py       # estéreo, SGBM, transformación, fusión, PLY
├── cloud_filters.py        # filtros de limpieza (planos, outliers, voxel, caja)
├── visor_open3d.py         # visor Open3D independiente
├── calibrate.py            # calibración por consola
├── iniciar.sh              # lanzador Linux
├── requirements.txt
├── demo.py                 # escena sintética de prueba (no evidencia física)
├── test_*.py               # pruebas unitarias
├── tablero_10x7.png / tablero_9x6.png  # patrones imprimibles usados por la app
├── sesiones/               # intentos/sesiones guardadas (pares A/B + calibración)
├── calibraciones/          # evidencia de calibración (calibration.npz + fotos)
└── capturas/               # imágenes usadas por este README (01–06)
```

## Pruebas

```bash
PYTHONPATH=. .venv/bin/python -m unittest -v test_calibration.py test_pipeline.py test_camera_controls.py test_filters.py
.venv/bin/python demo.py
```
Cubren calibración pinhole/fisheye, detección de tablero, pose/escala, reconstrucción, rechazo sin tablero, fusión multipar, bloqueo V4L2, filtros de planos/outliers/voxel/caja, historial y descubrimiento de pares de sesión. Suite actual: **24 tests OK**.

## Capturas del resultado

Imágenes almacenadas en `capturas/` (6 imágenes finales):

![Pipeline](capturas/05_pipeline.png)

*Figura 1 (referencia). Pipeline de MonoScan 3D: la calibración intrínseca se realiza una vez por cámara/configuración y se reutiliza; por cada sesión de escaneo se repiten N pares A/B (N ≥ 3, por ejemplo 12) manteniendo objeto y tablero fijos. Cada par produce una nube parcial en el mismo marco del tablero; al completar los N pares se fusionan y, opcionalmente, se aplican los filtros de limpieza para obtener la nube RGB final en milímetros.*

![Calibración](capturas/01_calibracion.png)

*Figura 2. Calibración con tablero 10×7 (9×6 esquinas internas) y cuadrado de 24 mm, modelo ojo de pez.*

![Pares](capturas/02_pares.png)

*Figura 3. Captura y validación de pares A/B con overlay del tablero y tabla de errores/baseline.*

![Nube bruta](capturas/03_nube_bruta.png)

*Figura 4. Nube de puntos bruta del intento 3 (634,883 puntos), incluyendo piso y objeto, visualizada en CloudCompare.*

![Nube limpia](capturas/04_nube_limpia.png)

*Figura 5. Nube de puntos RGB limpia de la botella tras la limpieza y el recorte rectangular, visualizada en CloudCompare.*

![Panetón limpio](capturas/06_paneton_limpio.png)

*Figura 6. Nube de puntos RGB limpia de un panetón (8,254 puntos) obtenida en la sesión `sesiones/paneton_limpio` (14 pares, 559,476 puntos brutos), visualizada en CloudCompare.*

## Limitaciones y alcance

- Estéreo pasivo: falla en superficies lisas, brillantes, transparentes o sin textura; puede presentar huecos por oclusión.
- Un par solo cubre la superficie visible/solapada; para más cobertura, captura varios pares con objeto y tablero fijos.
- Si se mueve el tablero u objeto entre pares, las nubes no se alinean automáticamente (no hay ICP).
- **Escala métrica y precisión:** todas las coordenadas están en milímetros porque el tamaño físico del cuadrado del tablero (24 mm) define la escala. Para que sea confiable, el lado del cuadrado debe medirse con precisión (regla o calibre), el tablero debe ser rígido, plano y mate (sin reflejos ni arrugas) y la calibración debe cubrir los bordes de la imagen para corregir bien la distorsión. Además, el desplazamiento de la cámara entre A y B debe ser de aproximadamente 5–10 % de la distancia al objeto: muy pequeño reduce la precisión en profundidad; demasiado grande pierde solapamiento entre ambas vistas.
- **RMS en píxeles ≠ error en milímetros:** el RMS de calibración (por ejemplo, 0.833 px) mide cuánto se desvían las esquinas reales del tablero de las predichas por el modelo de cámara; es un error de reproyección en píxeles, no el error métrico de la nube. Para conocer el error real en milímetros conviene medir un objeto de dimensiones conocidas con calibre o regla y compararlo con la nube en CloudCompare u Open3D.
- **No se realiza reconstrucción de superficie ni mallado**: la entrega es la nube de puntos RGB limpia en milímetros.
