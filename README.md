# IA_TKD

Evaluacion automatica de tecnicas de taekwondo ITF a partir de video.
El alumno se pone delante de la camara, elige que va a hacer, y el sistema
propone una nota del 0 al 10 con el desglose y los errores concretos.
**El sabum-nim tiene la ultima palabra**: puede ajustar la nota, y su
correccion queda guardada.

## Puesta en marcha

Requiere **Python 3.12** (mediapipe no publica ruedas para 3.13+).

```bash
py -3.12 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe rebuild_references.py
```

## Uso

```bash
# Evaluar a un alumno (elige la tecnica en pantalla)
.venv/Scripts/python.exe live_capture.py --alumno "Rafa"

# Directamente una tecnica, con una camara IP del dojang
.venv/Scripts/python.exe live_capture.py --alumno "Rafa" --tecnica "bakat palmok" \
    --camera "rtsp://usuario:clave@192.168.1.50:554/stream1"

# Panel de clase (se abre en el movil)
.venv/Scripts/python.exe panel.py --abrir

# Casos de prueba para ensayar la demo
.venv/Scripts/python.exe demo_casos.py
```

En la pantalla de resultado: flechas o `+`/`-` ajustan la nota, `ENTER`
confirma, `ESC` deja la automatica.

## Como esta montado

| Fichero | Que hace |
|---|---|
| `pose_utils.py` | Extrae la pose. Coordenadas **world 3D** y timestamps reales |
| `features.py` | Marco canonico del tronco y metricas de taekwondo |
| `scoring.py` | Comparacion DTW, tolerancia y nota |
| `catalog.py` | Descubre las tecnicas recorriendo `Videos/` |
| `session.py` | Guarda sesiones y correcciones del sabum-nim |
| `live_capture.py` | Captura, pantalla de resultado y correccion |
| `panel.py` | Panel de clase en HTML |
| `rebuild_references.py` | Regenera los patrones de `Videos/` |
| `demo_casos.py` | Casos de prueba para la demo |

Anadir una tecnica nueva es dejar su video en `Videos/<tipo>/<nombre>/` y
ejecutar `rebuild_references.py`. No se toca codigo.

## Comprobacion

```bash
.venv/Scripts/python.exe -m pytest tests/ -v
```

El banco de pruebas comprueba que la nota **no** cambia con la camara ni con
los fps, y que **si** se hunde con los errores reales:

| Caso | Motor viejo | Ahora |
|---|---|---|
| Referencia contra si misma | 98.1 | 100.0 |
| Otra relacion de aspecto | 81.4 | 100.0 |
| Mitad de fps | 85.0 | 95.5 |
| Practicante de otro tamano | 96.1 | 100.0 |
| Pausa inicial de 2 s | 78.6 | 99.3 |
| **Espejo (brazo cambiado)** | **98.1** | **1.0** |
| Tecnica distinta | 34.1 | 3.1 |
| Ruido aleatorio | 28.6 | 0.2 |

## Limitaciones conocidas

- **La profundidad de una sola camara pierde precision**, y mucho mas con
  avatares 3D que con personas. Medida sobre el pie, que es un segmento rigido
  y por tanto no puede cambiar de longitud, la fiabilidad sale 0.17 con el
  avatar CGI y 0.53 con una persona real; la dispersion de la postura entre
  ejecuciones correctas baja de 1.10 a 0.38 anchos de hombro. MediaPipe esta
  entrenado con personas, no con renders. Por eso el largo de la postura solo
  se da **comparado con la referencia**, y los avisos de postura se callan
  cuando la fiabilidad esta por debajo de 0.40. Grabar en el dojang mejora
  esto solo; calibrar el suelo de una camara fija o poner dos camaras a 90
  grados lo resuelve del todo.
- **Una sola persona.** MediaPipe Pose no detecta dos, asi que los combates a
  uno, dos y tres pasos necesitan migrar a `PoseLandmarker` con `num_poses=2`
  o a YOLOv8-pose.
- **Tuls completos.** Los giros de 90/180/270 grados pierden informacion con
  una camara. El marco canonico ayuda, pero la solucion son dos camaras.
- **Los videos de `Videos/` no son propios y son de fuentes distintas**: el de
  Bakat Palmok es un avatar 3D de dubaitkd.com y el de An Palmok es una persona
  real de otra procedencia. Sustituir por grabaciones del dojang antes de usar
  esto como producto.
- **Con referencias cortas la pose clave es inestable.** Con un clip de 2.5 s,
  el frame de la pose clave se desplaza mucho entre repeticiones y la altura
  medida llega a variar 0.67 entre ejecuciones que son correctas. Por eso el
  umbral de altura esta en 0.70: sigue detectando un bloqueo a la altura
  equivocada (kaunde y nopunde estan separados por ~1.0) pero no salta por
  ruido. Con referencias mas largas del dojang se podra afinar.
- **La etiqueta najunde/kaunde/nopunde esta calibrada con solo dos ejemplos**,
  los dos videos que llevan la altura en el nombre. Acierta en ambos, pero no
  hay ningun ejemplo de najunde. Rehacer la calibracion con grabaciones del
  dojang antes de fiarse de esa etiqueta.
- **Los patrones sacados de videos tutorial no sirven tal cual.** Traen
  caratula, explicaciones y la tecnica repetida a los dos lados, y las medidas
  salen absurdas (una apertura de postura de 2 cm). Recortar el tramo util:
  `rebuild_references.py --force --solo NOMBRE --desde 43 --hasta 45.5`.
- **Las sesiones anteriores a este motor** (las que no llevan `nota_10`) se
  calificaron con la version que no discriminaba y no se pueden recalcular:
  solo guardaban las notas, no las poses. El panel las excluye.
