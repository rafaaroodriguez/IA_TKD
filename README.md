# IA_TKD

Evaluacion automatica de tecnicas de taekwondo ITF a partir de video.
El alumno se pone delante de la camara, elige que va a hacer, y el sistema
propone una nota del 0 al 10 con el desglose y los errores concretos.
**El sabum-nim tiene la ultima palabra**: puede ajustar la nota, y su
correccion queda guardada.

## Instalacion en un ordenador nuevo

Requiere **Python 3.12** (mediapipe no publica ruedas para 3.13+).

Doble clic en **`instalar.bat`**: crea el entorno, instala las dependencias y
genera los patrones. Un par de minutos.

Ese ultimo paso no es opcional. Los `.npz` **no viajan en el repositorio**
(estan en `.gitignore`), asi que al clonar hay videos pero no patrones y el
catalogo sale vacio. Y los recortes de cada video estan guardados en su
`recorte.json`, de modo que los patrones salen identicos a los del ordenador de
origen: sin eso, la tecnica de An Palmok se regeneraria del video entero y
volveria al 79% de deteccion con medidas absurdas.

A mano seria:

```bash
py -3.12 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe rebuild_references.py
```

## Uso

Doble clic en **`IA_TKD.bat`**. Eliges alumno, eliges tecnica, cuenta atras,
graba, sale la nota y el sabum-nim la ajusta si quiere. Sin escribir comandos y
sin ventana de terminal.

Los alumnos salen de `Alumnos.txt` (uno por linea) y de las sesiones ya
guardadas. Ese fichero se edita con el Bloc de notas y **ahi si valen tildes y
enies**: la entrada de texto de OpenCV no las admite, pero elegir de la lista
si, asi que un nombre escrito una vez ya se puede seleccionar siempre.

Si algo falla arrancando asi, la traza queda en `error.log` (con `pythonw` no
hay consola donde verla).

Tambien se puede usar desde la linea de comandos:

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
| `app.py` | Aplicacion: alumno, tecnica, grabar, nota. El punto de entrada |
| `IA_TKD.bat` | Lanzador de escritorio, sin consola |
| `instalar.bat` | Instalacion en un ordenador nuevo |
| `Videos/<tec>/recorte.json` | Tramo util del video, para que el patron se regenere igual |
| `live_capture.py` | Captura, pantalla de resultado y correccion |
| `panel.py` | Panel del gimnasio: clase, alumno y comparación de mejoría |
| `esqueleto.py` | Dibujo del muñeco, compartido por el panel y el visor |
| `rebuild_references.py` | Regenera los patrones de `Videos/` |
| `demo_casos.py` | Casos de prueba para la demo |
| `diagnosticar.py` | Explica por que salio la nota que salio |
| `recalcular.py` | Repuntua sesiones guardadas con el motor actual |
| `ficha.py` | Representación anónima de la técnica: direcciones de hueso, sin cuerpo |
| `visor.py` | La técnica animada sobre un muñeco estándar, para el alumno |
| `silencio.py` | Calla el ruido de arranque de MediaPipe |

Anadir una tecnica nueva es dejar su video en `Videos/<tipo>/<nombre>/` y
ejecutar `rebuild_references.py`. No se toca codigo.

## Qué se guarda de cada evaluación

Tres ficheros por sesión, con niveles de sensibilidad muy distintos:

| Fichero | Qué lleva | Tamaño |
|---|---|---|
| `.json` | Nota, desglose, errores, corrección del maestro | ~2 KB |
| `.npz` | Esqueleto completo: coordenadas 3D, tiempos, confianza | ~350 KB |
| `.ficha.json` | **Solo la técnica**: direcciones de hueso, sin longitudes | ~17 KB |

La ficha es la pieza pensada para enseñársela al alumno. Separa dos cosas que
en la nube de puntos van pegadas:

    la DIRECCION de cada hueso  ->  es la técnica
    la LONGITUD  de cada hueso  ->  es la persona

Guardando solo las direcciones se conserva el movimiento entero (los ángulos
articulares salen idénticos, hay una prueba que lo comprueba) y se descartan la
estatura, las proporciones y el tamaño. Al dibujarla se aplican longitudes de un
muñeco estándar, así que el alumno ve su técnica sobre una figura que no es su
cuerpo.

```bash
.venv/Scripts/python.exe visor.py --abrir      # una sesión suelta
.venv/Scripts/python.exe panel.py --abrir      # el gimnasio entero
```

El panel tiene tres vistas: la **clase** (todos los alumnos, su última nota, su
media y su tendencia), el **alumno** (su historial y la evolución de la nota) y
la **mejoría**, que pone la misma técnica de la primera vez y de la última
animadas a la vez. Esa última es la que enseña el progreso de verdad: que una
nota suba de 6.6 a 9.1 es un número, pero ver las dos ejecuciones juntas se
entiende sin explicar nada.

Solo se incrusta el dibujo de la primera y la última ejecución de cada técnica.
Si se incrustaran todas, el panel crecería sin límite según el gimnasio use el
sistema; las demás se abren con `visor.py`.

**Aviso honesto:** la ficha es dato *pseudonimizado*, no anónimo. La forma de
moverse sigue siendo un rasgo personal, y una ficha asociada a un nombre sigue
siendo dato personal. Lo que sí es cierto es que es mucho menos sensible que el
`.npz`, y muchísimo menos que un vídeo. Es la única de las tres que tendría
sentido que algún día viajara a un servidor.

## Depurar

MediaPipe escupe avisos al arrancar (`W0000 ... inference_feedback_manager`,
`absl::InitializeLog`, el deprecation de protobuf). Estan silenciados: los de
Python con `warnings`, y los de la capa C++ redirigiendo el descriptor de
stderr durante la inferencia, que es la unica forma porque se escriben antes de
que absl este inicializado. Fuera de esas llamadas el stderr sigue vivo y los
errores de verdad se ven enteros.

Para verlos todos:

```powershell
$env:IA_TKD_VERBOSO = "1"
```

## Comprobacion

```bash
.venv/Scripts/python.exe -m pytest tests/ -v
```

La nota se compone de **criterios medidos**, cada uno con su nombre y su
unidad: postura (22%), forma del movimiento (20%), lado de ejecucion (18%),
altura de la tecnica (15%), ritmo (13%) y potencia (12%). Cada punto perdido
tiene un motivo que el maestro puede comprobar a ojo.

No siempre fue asi: al principio la nota salia de un unico parecido global
entre el alumno y el patron. Con un video real de otra persona ejecutando la
tecnica **correctamente** (todas las medidas coincidiendo) eso daba 0.5 sobre
10, porque las posiciones dependen de las proporciones del cuerpo. Se probaron
cinco arreglos -- repesar posiciones frente a angulos, meter variacion
morfologica en la tolerancia, usar dos referencias reales, normalizar por la
longitud de cada cadena de huesos, y comparar solo angulos -- y en todos la
distancia de "otra persona haciendolo bien" (1.95) quedaba igual que la de
"otra tecnica" (1.99) o "un tul entero" (2.19). Dos practicantes distintos se
separan tanto como dos tecnicas de la misma familia: es una propiedad del
dominio. Ese mismo video saca ahora 8.3.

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
| Ruido aleatorio | 28.6 | 2 |
| **Otra persona haciendolo BIEN** | 5 | **83** |

Contrapartida honesta: al conseguir que funcione entre personas distintas se
perdio separacion frente a tecnicas parecidas. Una tecnica de la misma familia
con la altura equivocada saca 6.2 sobre 10 en vez de casi cero, pero **dice
que falla** ("altura equivocada: sale nopunde y deberia ser kaunde"), que es lo
que un alumno puede corregir. Un tul entero evaluado contra una tecnica suelta
saca 7.2, que es el punto mas debil que queda.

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
