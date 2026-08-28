"""
scoring.py
Motor de puntuacion.

Cambios respecto a la version anterior, que no discriminaba (una ejecucion real
sacaba 23-49 y el ruido aleatorio 28.6):

  - se compara sobre caracteristicas invariantes a camara y tamano (features.py)
  - todo lo temporal se mide en SEGUNDOS, no en frames
  - se recorta automaticamente la pausa inicial y final
  - las constantes magicas (/70, *4, *60, *200) se sustituyen por una escala
    estimada de la propia referencia: cuanto puede variar una ejecucion que
    sigue siendo correcta
  - la lateralidad se comprueba de forma explicita
"""

import numpy as np

import features as F
from pose_utils import IDX, KEYPOINT_NAMES, resample

# La nota se compone de criterios MEDIDOS, cada uno con su nombre y su unidad,
# en vez de apoyarse en un parecido global.
#
# El motivo esta medido: la distancia DTW global no separa "otra persona
# haciendolo bien" (1.946) de "otra tecnica" (1.991) ni de "un tul entero"
# (2.188). Se probaron cuatro caminos para arreglarlo -- repesar posiciones
# frente a angulos, meter variacion morfologica en la tolerancia, usar dos
# referencias reales, y normalizar las posiciones por la longitud de cada
# cadena de huesos -- y los cuatro dejan el ratio en ~4.3x tanto para la
# ejecucion correcta como para la tecnica equivocada. Dos practicantes
# distintos se separan tanto como dos tecnicas de la misma familia: es una
# propiedad del dominio, no un fallo de normalizacion.
#
# Lo que si discrimina son las medidas concretas, y ademas cada punto perdido
# queda explicado con algo que el maestro puede comprobar a ojo.
DEFAULT_WEIGHTS = {
    "postura": 0.22,
    "forma": 0.20,
    "lateralidad": 0.18,
    "altura": 0.15,
    "ritmo": 0.13,
    "potencia": 0.12,
}

ETIQUETAS = {
    "postura": "postura",
    "forma": "forma del movimiento",
    "lateralidad": "lado de ejecucion",
    "altura": "altura de la tecnica",
    "ritmo": "ritmo y tiempo",
    "potencia": "potencia",
}

RATE_HZ = 30.0
MIRROR_CAP = 35.0  # techo de nota si la tecnica se hace con el lado cambiado


# --------------------------------------------------------------------------
# Preparacion
# --------------------------------------------------------------------------

def trim_idle(seq, quiet_fraction=0.12, margin_s=0.15):
    """
    Recorta la entrada y la salida sin actividad. En el motor anterior, dos
    segundos de pausa antes de empezar costaban 20 puntos de nota.
    """
    if len(seq) < 5:
        return seq

    feats = F.feature_matrix(seq)
    speed = np.linalg.norm(np.diff(feats, axis=0), axis=1)
    if not np.isfinite(speed).any() or np.nanmax(speed) <= 1e-9:
        return seq

    # El umbral se calcula sobre el percentil 90, no sobre el maximo. Un solo
    # pico de deteccion disparaba el maximo y entonces "todo lo que no llegue
    # al 12% del pico" se llevaba por delante la tecnica entera: una captura
    # real se quedaba en 0.5 s cuando la referencia dura 1.9 s.
    referencia_vel = float(np.nanpercentile(speed, 90))
    active = np.where(speed > quiet_fraction * referencia_vel)[0]
    if len(active) == 0:
        return seq

    dt = np.median(np.diff(seq.t)) if len(seq) > 1 else 1.0 / RATE_HZ
    margin = max(1, int(margin_s / max(dt, 1e-6)))
    i0 = max(0, active[0] - margin)
    i1 = min(len(seq) - 1, active[-1] + 1 + margin)
    if i1 - i0 < 5:
        return seq
    return seq.slice(slice(i0, i1 + 1))


def prepare(seq):
    """Recorta la pausa y lleva la secuencia a una rejilla temporal fija."""
    return resample(trim_idle(seq), RATE_HZ)


# --------------------------------------------------------------------------
# DTW
# --------------------------------------------------------------------------

def dtw_align(seq_a, seq_b, band_fraction=0.25):
    """
    DTW con matriz de distancias vectorizada y banda de Sakoe-Chiba.

    La version anterior recorria la matriz en Python puro sin banda, lo que con
    un tul largo son millones de iteraciones. Ademas su reconstruccion del
    camino terminaba al llegar a un borde y dejaba el tramo restante sin
    recorrer; aqui se completa hasta el origen.
    """
    n, m = len(seq_a), len(seq_b)
    if n == 0 or m == 0:
        raise ValueError("Secuencia vacia en el alineamiento.")

    d = np.linalg.norm(seq_a[:, None, :] - seq_b[None, :, :], axis=2)

    band = max(int(band_fraction * max(n, m)), abs(n - m) + 1)
    cost = np.full((n + 1, m + 1), np.inf)
    cost[0, 0] = 0.0
    for i in range(1, n + 1):
        j_lo = max(1, int((i - 1) * m / n) + 1 - band)
        j_hi = min(m, int((i - 1) * m / n) + 1 + band)
        for j in range(j_lo, j_hi + 1):
            cost[i, j] = d[i - 1, j - 1] + min(
                cost[i - 1, j], cost[i, j - 1], cost[i - 1, j - 1])

    path = []
    i, j = n, m
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        options = (cost[i - 1, j - 1], cost[i - 1, j], cost[i, j - 1])
        step = int(np.argmin(options))
        if step == 0:
            i, j = i - 1, j - 1
        elif step == 1:
            i -= 1
        else:
            j -= 1
    # completa el tramo que quede pegado a un borde
    while i > 0:
        i -= 1
        path.append((i, 0))
    while j > 0:
        j -= 1
        path.append((0, j))
    path.reverse()

    return float(cost[n, m] / max(len(path), 1)), np.array(path)


def dtw_subsequence(largo, corto):
    """
    DTW de subsecuencia: encuentra DONDE encaja mejor `corto` dentro de `largo`.

    A diferencia del DTW normal, el alineamiento puede empezar y terminar en
    cualquier punto de la secuencia larga (coste inicial cero en toda la
    columna 0, y final el mejor de la ultima columna).

    Hace falta porque el alumno graba mucho mas de lo que dura la tecnica: una
    captura real de 33 s contra un patron de 2.5 s no se puede alinear entera,
    y el DTW normal daba precision 7 y ritmo 0 sin que la ejecucion tuviera
    nada de malo. Ademas es como se va a usar en el dojang, con la camara
    grabando mientras la gente practica.

    Devuelve (distancia_normalizada, i_inicio, i_fin).
    """
    n, m = len(largo), len(corto)
    if n == 0 or m == 0:
        raise ValueError("Secuencia vacia en la localizacion.")

    d = np.linalg.norm(largo[:, None, :] - corto[None, :, :], axis=2)

    cost = np.full((n + 1, m + 1), np.inf)
    # ojo: 'largo' es el parametro de entrada, la matriz de longitudes de
    # camino necesita otro nombre o lo pisa
    pasos = np.zeros((n + 1, m + 1))
    inicio = np.zeros((n + 1, m + 1), dtype=int)
    cost[:, 0] = 0.0  # el patron puede empezar en cualquier punto del alumno
    inicio[:, 0] = np.arange(n + 1)

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            opciones = (cost[i - 1, j - 1], cost[i - 1, j], cost[i, j - 1])
            paso = int(np.argmin(opciones))
            previo = ((i - 1, j - 1), (i - 1, j), (i, j - 1))[paso]
            cost[i, j] = d[i - 1, j - 1] + opciones[paso]
            pasos[i, j] = pasos[previo] + 1
            inicio[i, j] = inicio[previo]

    # Elegir el final no es trivial y las dos opciones obvias fallan, cada una
    # hacia un lado:
    #   - por coste TOTAL gana siempre el camino mas corto: comprimia el patron
    #     entero contra un puñado de fotogramas y devolvia 1.0 s para una
    #     tecnica de 2.5 s, cayendo en un trozo donde el alumno estaba de pie
    #   - por coste MEDIO gana el mas largo: alarga el tramo con fotogramas
    #     quietos, que son baratos, y devolvia 10.7 s
    # La solucion es acotar cuanto puede estirarse o comprimirse el
    # alineamiento: el tramo del alumno tiene que durar entre la mitad y el
    # doble que el patron. Dentro de ese margen ya se elige por coste medio.
    finales = np.arange(1, n + 1)
    tramo = finales - inicio[1:, m]
    valido = (tramo >= 0.5 * m) & (tramo <= 2.0 * m)
    medio = cost[1:, m] / np.maximum(pasos[1:, m], 1.0)
    medio = np.where(valido, medio, np.inf)

    if not np.isfinite(medio).any():  # ninguna ventana cumple: se coge la mejor
        medio = cost[1:, m] / np.maximum(pasos[1:, m], 1.0)

    i_fin = int(np.argmin(medio)) + 1
    return (float(medio[i_fin - 1]), int(inicio[i_fin, m]), i_fin - 1)


def localizar_ejecucion(student, reference, margen_s=0.25):
    """
    Recorta de la grabacion del alumno el tramo que corresponde a la tecnica.

    Si el alumno repite la tecnica varias veces, se queda con la repeticion que
    mejor encaja con el patron, que es lo razonable: se evalua lo que hizo, no
    el rato que estuvo delante de la camara.
    """
    fs = F.feature_matrix(student)
    fr = F.feature_matrix(reference)
    _, i0, i1 = dtw_subsequence(fs, fr)

    dt = float(np.median(np.diff(student.t))) if len(student) > 1 else 1.0 / RATE_HZ
    margen = max(1, int(margen_s / max(dt, 1e-6)))
    i0 = max(0, i0 - margen)
    i1 = min(len(student) - 1, i1 + margen)
    if i1 - i0 < 5:
        return student, None

    # Segundo recorte fino sobre el tramo localizado: el margen que se anade
    # por seguridad arrastra fotogramas del alumno parado, y esos frames casi
    # quietos falsean la suavidad y el equilibrio, que se miden sobre
    # aceleraciones.
    tramo = trim_idle(student.slice(slice(i0, i1 + 1)))
    return tramo, (float(tramo.t[0]), float(tramo.t[-1]))


# --------------------------------------------------------------------------
# Escala de tolerancia
# --------------------------------------------------------------------------

def _time_scaled(seq, factor):
    s = seq.copy()
    s.t = s.t * factor
    return resample(s, RATE_HZ)


def variacion_suave(seq, sigma, seed, ventana_s=0.35):
    """
    Perturbacion que imita como varia de verdad una ejecucion repetida.

    Es ruido SUAVIZADO en el tiempo, no ruido blanco por fotograma. La
    diferencia importa mucho: el ruido blanco mete un temblor artificial que
    dispara la velocidad angular y la aceleracion, y hundia potencia a 30 y
    presentacion a 47 en una ejecucion que por lo demas era correcta. Dos
    ejecuciones correctas del mismo practicante se diferencian en amplitud y
    en ritmo, que es lo lento, no en temblor de un fotograma al siguiente.
    """
    rng = np.random.default_rng(seed)
    s = seq.copy()

    dt = float(np.median(np.diff(s.t))) if len(s) > 1 else 1.0 / RATE_HZ
    ancho = max(3, int(ventana_s / max(dt, 1e-6)) | 1)
    nucleo = np.ones(ancho) / ancho

    bruto = rng.normal(0.0, sigma, s.world.shape)
    suave = np.empty_like(bruto)
    for k in range(bruto.shape[1]):
        for c in range(3):
            suave[:, k, c] = np.convolve(bruto[:, k, c], nucleo, mode="same")
    # el suavizado reduce la amplitud; se reescala para conservar sigma
    suave *= np.sqrt(ancho)

    s.world = s.world + suave
    return s


# Esqueleto como cadena de huesos, para poder cambiar las proporciones del
# cuerpo sin tocar los angulos. "hip_c" y "shoulder_c" son puntos virtuales
# (centro de caderas y de hombros).
_HUESOS = [
    ("hip_c", "left_hip", "pelvis"), ("hip_c", "right_hip", "pelvis"),
    ("hip_c", "shoulder_c", "tronco"),
    ("shoulder_c", "left_shoulder", "hombros"),
    ("shoulder_c", "right_shoulder", "hombros"),
    ("shoulder_c", "nose", "cuello"),
    ("left_shoulder", "left_elbow", "brazo"),
    ("right_shoulder", "right_elbow", "brazo"),
    ("left_elbow", "left_wrist", "antebrazo"),
    ("right_elbow", "right_wrist", "antebrazo"),
    ("left_wrist", "left_index", "mano"), ("right_wrist", "right_index", "mano"),
    ("left_hip", "left_knee", "muslo"), ("right_hip", "right_knee", "muslo"),
    ("left_knee", "left_ankle", "pierna"), ("right_knee", "right_ankle", "pierna"),
    ("left_ankle", "left_heel", "pie"), ("right_ankle", "right_heel", "pie"),
    ("left_heel", "left_foot_index", "pie"),
    ("right_heel", "right_foot_index", "pie"),
]


def variacion_morfologica(seq, amplitud=0.12, seed=0):
    """
    Genera "la misma ejecucion hecha por otra persona": mantiene todos los
    angulos y cambia las proporciones del cuerpo (brazos, piernas, tronco,
    ancho de hombros).

    Es la pieza que faltaba en la estimacion de tolerancia. Todas las demas
    variantes perturban la referencia contra si misma, asi que la tolerancia
    respondia a "cuanto varia ESTE practicante entre repeticiones" y no a
    "cuanto se separan dos practicantes distintos haciendolo bien". Con una
    ejecucion real de otra persona, correcta y con todas las medidas
    coincidiendo, la distancia salia 4.5 veces la tolerancia y el sistema la
    daba por tecnica equivocada. Sin esto, el sistema solo puntua bien a quien
    grabo la referencia.
    """
    rng = np.random.default_rng(seed)
    factores = {}

    s = seq.copy()
    p = s.world
    n = len(p)

    def pos(nombre):
        if nombre == "hip_c":
            return (p[:, IDX["left_hip"]] + p[:, IDX["right_hip"]]) / 2.0
        if nombre == "shoulder_c":
            return (p[:, IDX["left_shoulder"]] + p[:, IDX["right_shoulder"]]) / 2.0
        return p[:, IDX[nombre]]

    nuevo = {"hip_c": np.zeros((n, 3))}
    for padre, hijo, grupo in _HUESOS:
        if grupo not in factores:
            factores[grupo] = 1.0 + rng.uniform(-amplitud, amplitud)
        hueso = pos(hijo) - pos(padre)
        nuevo[hijo] = nuevo[padre] + hueso * factores[grupo]

    for nombre in KEYPOINT_NAMES:
        if nombre in nuevo:
            s.world[:, IDX[nombre]] = nuevo[nombre]
    return s


def _warp_time(seq, intensidad, seed):
    """Estira y encoge el ritmo de forma no lineal, como una ejecucion real."""
    rng = np.random.default_rng(seed)
    s = seq.copy()
    n = len(s)
    if n < 4:
        return s
    fase = rng.uniform(0, 2 * np.pi)
    u = np.linspace(0.0, 1.0, n)
    u = u + intensidad * np.sin(2 * np.pi * u + fase) / (2 * np.pi)
    u = np.maximum.accumulate(u - u[0])
    s.t = s.t[0] + u / max(u[-1], 1e-9) * max(s.duration, 1e-6)
    return resample(s, RATE_HZ)


def estimate_tolerance(reference_seq, seed=0):
    """
    Estima cuanta distancia DTW separa dos ejecuciones que siguen siendo "la
    misma ejecucion correcta", generando variantes sinteticas de la referencia
    (velocidad +-20%, ruido de deteccion).

    Con un solo video de referencia esto es lo que sustituye a las constantes
    inventadas. Cuando haya varias grabaciones por tecnica, esta misma funcion
    puede estimarlo de los datos reales sin tocar nada mas.
    """
    ref = prepare(reference_seq)
    base = forma_features(ref)

    variants = [
        _time_scaled(ref, 1.2), _time_scaled(ref, 0.8),
        _warp_time(ref, 0.25, seed), _warp_time(ref, -0.25, seed + 1),
        variacion_suave(ref, 0.012, seed),
    ]

    # No se mete aqui variacion_morfologica (otro practicante) a proposito.
    # Ensancha la tolerancia de 0.43 a 0.91, y con eso una tecnica DISTINTA
    # pasa de 3 a 44 sobre 100: se pierde la capacidad de discriminar. Es el
    # limite de tener una sola referencia, y no se arregla calibrando. Cuando
    # hay varias ejecuciones reales por tecnica, la tolerancia sale de ellas
    # (ver estimate_tolerance_multi) y el problema desaparece de raiz.
    ds = [dtw_align(forma_features(v), base)[0] for v in variants]

    # El maximo, no la media. La tolerancia es "la mayor desviacion que sigue
    # siendo la misma ejecucion correcta", y las variantes son muy dispares:
    # cambiar el ritmo se desvia poquisimo y cambiar la postura bastante mas.
    # Promediandolas, las temporales hundian la tolerancia y una ejecucion
    # correcta se quedaba en un 6.2 sobre 10.
    return max(float(np.max(ds)), 1e-3)


def estimate_tolerance_multi(referencias, seed=0):
    """
    Tolerancia a partir de VARIAS ejecuciones correctas de la misma tecnica.

    Es lo que de verdad resuelve el problema. Con una sola referencia hay que
    inventarse como varia una ejecucion correcta, y esa invencion no incluye
    "otro practicante": medido con una ejecucion real correcta de otra persona,
    la distancia daba 4.5 veces la tolerancia y el sistema la rechazaba. Pero
    ensanchar la tolerancia a mano para que quepa tampoco vale, porque entonces
    tambien cabe una tecnica distinta (de 3 a 44 sobre 100).

    Con dos o mas ejecuciones reales la tolerancia se mide en vez de inventarse:
    es lo que se separan entre si dos ejecuciones que ambas son correctas.

    Basta con dejar los videos en `Videos/<tipo>/<nombre>/refs/` y ejecutar
    rebuild_references.py.
    """
    preparadas = [prepare(r) for r in referencias]
    if len(preparadas) < 2:
        return estimate_tolerance(referencias[0], seed)

    feats = [F.feature_matrix(p) for p in preparadas]
    distancias = [dtw_align(feats[i], feats[j])[0]
                  for i in range(len(feats))
                  for j in range(i + 1, len(feats))]

    medida = max(float(np.max(distancias)), 1e-3)

    # Aviso importante y medido: si las referencias se separan MUCHO entre si,
    # la tolerancia se ensancha tanto que deja pasar cualquier cosa. Con dos
    # practicantes distintos la separacion medida fue 1.95, y con esa
    # tolerancia una tecnica distinta sacaba 84 sobre 100 y un tul entero 81.
    # La distancia DTW global no separa "otra persona" de "otra tecnica", asi
    # que ampliar la tolerancia sin mas no basta: hay que apoyarse en las
    # medidas concretas (postura, altura, lateralidad), que si discriminan.
    sintetica = estimate_tolerance(referencias[0], seed)
    if medida > 2.5 * sintetica:
        import warnings
        warnings.warn(
            "Las %d referencias de esta tecnica se separan mucho entre si "
            "(%.2f frente a %.2f de variacion esperada). La nota por parecido "
            "global sera poco fiable; los errores concretos de postura, altura "
            "y lateralidad siguen valiendo." % (len(referencias), medida, sintetica),
            RuntimeWarning, stacklevel=2)
    return medida


def forma_features(seq):
    """
    Caracteristicas para comparar la FORMA del movimiento: solo angulos
    articulares.

    Las posiciones se quedan fuera a proposito. Dependen de las proporciones
    del cuerpo, y por eso una ejecucion correcta de otra persona daba distancia
    1.95 cuando la tolerancia era 0.43. Los angulos son invariantes al tamano y
    a las proporciones por construccion: la misma ejecucion daba 0.138.

    Las posiciones siguen usandose donde de verdad hacen falta, que es para
    saber con que lado se ejecuta (detect_mirror): ahi el signo izquierda /
    derecha es justo la informacion que importa.
    """
    return F.joint_angles(seq.world) / 180.0


def _score_from_distance(d, tolerance):
    """
    Mapea distancia de forma -> 0..100.

    d50 = 3.4 tolerancias. Se calibro midiendo: una ejecucion correcta de otra
    persona se queda en 3.0 tolerancias y el ruido aleatorio en 16, asi que
    poner el 50 antes de 3 hundia a cualquiera que no fuese quien grabo el
    patron. Es un criterio de poco peso justamente porque no separa bien entre
    personas; el trabajo fino lo hacen los criterios medidos.
    """
    d50 = 3.4 * max(tolerance, 1e-9)
    return float(np.clip(100.0 / (1.0 + (d / d50) ** 2.5), 0.0, 100.0))


# --------------------------------------------------------------------------
# Metricas individuales
# --------------------------------------------------------------------------

def _ritmo_score(path, student, reference):
    """
    Desviacion temporal RELATIVA a la duracion, no en frames absolutos.
    La version anterior medía frames: con 451 frames de referencia, 25 frames
    de desfase ya daban 0, y por eso salia 0.0 en 8 de cada 12 sesiones.
    """
    if len(path) < 2:
        return 0.0
    ts = student.t[path[:, 0]] - student.t[0]
    tr = reference.t[path[:, 1]] - reference.t[0]
    ds, dr = max(student.duration, 1e-6), max(reference.duration, 1e-6)
    desvio = float(np.mean(np.abs(ts / ds - tr / dr)))  # fraccion de la duracion
    ritmo = 100.0 - desvio * 400.0
    # penaliza tambien una duracion total muy distinta
    ratio = ds / dr
    ritmo -= abs(np.log(ratio)) * 40.0
    return float(np.clip(ritmo, 0.0, 100.0))


def _equilibrio_score(student, reference):
    """
    Equilibrio: cuanto se desvia la cadera de estar centrada sobre la base de
    apoyo, y cuanto oscila. Se mide en el marco del cuerpo, asi que no depende
    de que la camara se mueva ni de la distancia.
    """
    def wobble(seq):
        canon, _ = F.canonical_frame(seq.world)
        base = (canon[:, IDX["left_ankle"], :] + canon[:, IDX["right_ankle"], :]) / 2.0
        lateral = base[:, 0]  # desplazamiento izquierda-derecha respecto a la cadera
        dt = np.maximum(np.diff(seq.t), 1e-6)
        vel = np.abs(np.diff(lateral)) / dt
        return float(np.std(lateral)), float(np.mean(vel))

    s_std, s_vel = wobble(student)
    r_std, r_vel = wobble(reference)
    d_std = abs(s_std - r_std) / max(r_std, 0.02)
    d_vel = abs(s_vel - r_vel) / max(r_vel, 0.05)
    return float(np.clip(100.0 - (d_std * 45.0 + d_vel * 35.0), 0.0, 100.0))


def _potencia_score(student, reference):
    """Velocidad angular punta en GRADOS POR SEGUNDO (antes: por frame)."""
    def peak_speed(seq):
        ang = F.joint_angles(seq.world)
        dt = np.maximum(np.diff(seq.t), 1e-6)[:, None]
        vel = np.abs(np.diff(ang, axis=0)) / dt
        return float(np.mean(np.percentile(vel, 90, axis=0)))

    s, r = peak_speed(student), max(peak_speed(reference), 1.0)
    ratio = s / r
    return float(np.clip(100.0 - abs(np.log(max(ratio, 1e-3))) * 110.0, 0.0, 100.0))


def _presentacion_score(student, reference):
    """Suavidad del brazo ejecutor: sacudidas por segundo al cuadrado."""
    def jerk(seq):
        canon, _ = F.canonical_frame(seq.world)
        side = F.executing_arm(seq)[0]
        key = "left_wrist" if side == "izquierdo" else "right_wrist"
        p = canon[:, IDX[key], :]
        dt = float(np.median(np.diff(seq.t)))
        acc = np.diff(p, n=2, axis=0) / max(dt ** 2, 1e-9)
        return float(np.mean(np.linalg.norm(acc, axis=1)))

    s, r = jerk(student), max(jerk(reference), 1e-3)
    return float(np.clip(100.0 - max(s / r - 1.0, 0.0) * 55.0, 0.0, 100.0))


# --------------------------------------------------------------------------
# Puntuacion
# --------------------------------------------------------------------------

def _nota_por_desviacion(desviacion, tolerancia):
    """
    Desviacion medida -> 0..100. A una tolerancia de desviacion da 50, al
    doble da 20. La tolerancia de cada criterio esta calibrada midiendo cuanto
    varia entre ejecuciones que son correctas.
    """
    return float(np.clip(100.0 / (1.0 + (desviacion / max(tolerancia, 1e-9)) ** 2.0),
                         0.0, 100.0))


def _criterios_medidos(m, ref, espejo):
    """
    Los criterios que se miden directamente, con su nombre y su tolerancia.

    Devuelve (notas, medibles). Un criterio que no se puede medir con garantias
    -- la postura cuando la profundidad no es fiable -- se marca como no medible
    y su peso se reparte entre los demas, en vez de inventar una nota.
    """
    notas, medibles = {}, {}

    fiable = min(m["fiabilidad_profundidad"],
                 ref["fiabilidad_profundidad"]) >= MIN_FIABILIDAD

    dev = abs(m["separacion_pies_hombros"] - ref["separacion_pies_hombros"])
    notas["postura"] = _nota_por_desviacion(dev, TOL_POSTURA)
    medibles["postura"] = fiable

    dev = abs(m["altura_tecnica_ratio"] - ref["altura_tecnica_ratio"])
    notas["altura"] = _nota_por_desviacion(dev, TOL_ALTURA)
    medibles["altura"] = True

    # Lateralidad: o esta bien o no. No tiene sentido darle medios puntos.
    notas["lateralidad"] = 0.0 if espejo else 100.0
    medibles["lateralidad"] = True

    return notas, medibles


# Criterios que NO se pueden acertar por casualidad. La altura y la lateralidad
# si: sobre ruido aleatorio salian 91 y 100, y regalaban 4 puntos sobre 10 a
# datos que ni siquiera son un cuerpo humano.
PLAUSIBILIDAD = ("postura", "forma", "ritmo", "potencia")


def _combinar(scores, weights, medibles=None, umbral_plausible=50.0):
    """
    Media ponderada, con dos salvedades.

    Los criterios que no se han podido medir con garantias reparten su peso
    entre los demas, en vez de inventarles una nota.

    Y por debajo de un minimo de plausibilidad la nota se desploma: la altura y
    la lateralidad pueden salir bien por azar (con ruido aleatorio daban 91 y
    100), asi que si la postura, el ritmo y la potencia estan todos por los
    suelos, lo que hay delante no es una tecnica y no puede puntuar.
    """
    medibles = medibles or {}
    activos = {k: w for k, w in weights.items() if medibles.get(k, True)}
    total_peso = sum(activos.values())
    if total_peso <= 0:
        return 0.0

    nota = sum(scores[k] * w for k, w in activos.items()) / total_peso

    plausible = np.mean([scores[k] for k in PLAUSIBILIDAD if k in scores])
    factor = float(np.clip(plausible / umbral_plausible, 0.0, 1.0))
    return float(nota * factor)


def detect_mirror(student, fs, fr, distance, margen=0.85):
    """
    Detecta si el alumno ha hecho la tecnica con el lado cambiado.

    Compara la distancia del alumno a la referencia con la de su version
    reflejada: si encaja claramente mejor reflejado, es que lo hizo al reves.

    Un intento anterior comparaba una "firma de lateralidad" (la diferencia
    izquierda-derecha de munecas y tobillos), pero esa magnitud resulta ser
    INVARIANTE al reflejo -- al reflejar se intercambian los dos lados y la
    diferencia queda igual -- asi que no podia detectar nada. Comparar las dos
    distancias es directo y no tiene ese punto ciego.
    """
    d_espejo, _ = dtw_align(F.feature_matrix(F.mirror_sequence(student)), fr)
    if distance <= 1e-9:
        return False, 1.0
    ratio = d_espejo / distance
    return bool(d_espejo < distance * margen), float(ratio)


def score_technique(student_seq, reference_seq, weights=None, tolerance=None):
    """
    Compara la ejecucion del alumno con la referencia.

    Devuelve nota sobre 10 y sobre 100, desglose por criterio, metricas
    legibles (postura en cm, altura del bloqueo, brazo ejecutor...) y la lista
    de errores explicitos detectados.
    """
    weights = weights or DEFAULT_WEIGHTS

    # reference_seq puede ser una sola ejecucion o una lista. Con varias, se
    # compara contra la que mejor encaje: dos practicantes correctos pueden
    # diferenciarse tanto entre si como de una tecnica distinta, asi que tener
    # varias ejecuciones de referencia es lo que hace que la nota signifique
    # algo para alguien que no sea quien grabo el patron.
    referencias = (list(reference_seq)
                   if isinstance(reference_seq, (list, tuple))
                   else [reference_seq])

    student = prepare(student_seq)
    if tolerance is None:
        tolerance = estimate_tolerance_multi(referencias)

    if len(referencias) == 1:
        reference = prepare(referencias[0])
    else:
        preparadas = [prepare(r) for r in referencias]
        fs_bruto = F.feature_matrix(student)
        reference = min(preparadas,
                        key=lambda p: dtw_align(fs_bruto, F.feature_matrix(p))[0])

    # Si la grabacion es bastante mas larga que la tecnica, primero se localiza
    # el tramo donde el alumno la hace. Sin esto, 33 s de grabacion contra un
    # patron de 2.5 s no se pueden alinear y todas las notas salen por los
    # suelos aunque la tecnica este bien hecha.
    grabacion_s = student.duration
    segmento = None
    if student.duration > 1.5 * reference.duration:
        student, segmento = localizar_ejecucion(student, reference)

    fs = F.feature_matrix(student)      # con posiciones: hace falta para el espejo
    fr = F.feature_matrix(reference)
    distance, path = dtw_align(forma_features(student), forma_features(reference))

    metricas = F.technique_metrics(student)
    metricas_ref = F.technique_metrics(reference)
    espejo, corr = detect_mirror(student, fs, fr, distance)

    scores = {
        "forma": _score_from_distance(distance, tolerance),
        "ritmo": _ritmo_score(path, student, reference),
        "potencia": _potencia_score(student, reference),
    }
    medidos, medibles = _criterios_medidos(metricas, metricas_ref, espejo)
    scores.update(medidos)

    nota = _combinar(scores, weights, medibles)

    errores = []
    if espejo:
        m_ref = F.technique_metrics(reference)
        errores.append(
            "Tecnica ejecutada con el lado cambiado: la referencia la hace con "
            "el brazo %s." % m_ref["brazo_ejecutor"])
        nota = min(nota, MIRROR_CAP)

    metricas = F.technique_metrics(student)
    metricas_ref = F.technique_metrics(reference)

    # Una ejecucion mucho mas corta que el patron casi nunca es "lo ha hecho
    # rapido": es que no se ha grabado la tecnica entera, o el alumno estaba
    # parado casi todo el rato. Conviene decirlo, porque explica la nota baja
    # mucho mejor que "no se corresponde con esta tecnica".
    if student.duration < 0.45 * reference.duration:
        errores.append(
            "La ejecucion dura %.1f s y el patron %.1f s: puede que no se haya "
            "grabado la tecnica entera."
            % (student.duration, reference.duration))

    # Los errores concretos se dan SIEMPRE que las medidas sean fiables, aunque
    # la precision este por los suelos. Decir solo "no se corresponde con esta
    # tecnica" no ayuda a nadie: si el sistema ha medido que la postura son
    # 30 cm y deberian ser 81, eso es justo lo que hay que decirle al alumno, y
    # ademas explica por que la precision es baja.
    concretos = _errores_de_metricas(metricas, metricas_ref)

    if espejo:
        pass  # ya se ha dicho lo importante: la hizo con el lado cambiado
    elif scores["forma"] < 25.0:
        if concretos:
            errores.insert(0, "El movimiento no se corresponde con esta tecnica:")
        else:
            errores.insert(0, "El movimiento no se corresponde con esta tecnica.")
    errores += concretos

    return {
        "nota_10": round(nota / 10.0, 1),
        "nota_final": round(float(np.clip(nota, 0.0, 100.0)), 1),
        "desglose": {k: round(v, 1) for k, v in scores.items()},
        "pesos": weights,
        "metricas": metricas,
        "metricas_referencia": metricas_ref,
        "errores": errores,
        "diagnostico": {
            "grabacion_s": round(grabacion_s, 2),
            "segmento_evaluado": ([round(segmento[0], 2), round(segmento[1], 2)]
                                  if segmento else None),
            "distancia_dtw": round(distance, 4),
            "tolerancia": round(tolerance, 4),
            "ratio_espejo": round(corr, 3),
            "espejo": bool(espejo),
        },
    }


# Umbral de la postura, en anchos de hombro. Calibrado midiendo la dispersion
# entre ejecuciones que SON correctas: con una persona real el peor caso es
# 0.38, asi que por debajo de ~0.45 no se puede distinguir un error de verdad
# del ruido de medida. Equivale a unos 15 cm, que es un fallo de postura que se
# ve a simple vista.
TOL_POSTURA = 0.45

# Por debajo de esta fiabilidad de profundidad no se avisa de nada de postura.
# El avatar CGI de los videos didacticos se queda en 0.17 (dispersion de hasta
# 1.10 anchos de hombro entre ejecuciones correctas) y generaba avisos falsos;
# una persona real llega a 0.53. MediaPipe esta entrenado con personas, no con
# renders 3D.
MIN_FIABILIDAD = 0.40

# Umbral de la altura, tambien calibrado con la dispersion entre ejecuciones
# correctas: llega a 0.67 con la referencia corta de 2.5 s, porque en un clip
# tan breve la pose clave se desplaza mucho de una repeticion a otra. Sigue
# siendo util: kaunde y nopunde estan separados por ~1.0, asi que el aviso salta
# cuando de verdad se ha bloqueado a otra altura, no por ruido de medida.
# Con referencias mas largas del dojang se podra bajar.
TOL_ALTURA = 0.70


def _errores_de_metricas(m, ref, tol_postura=TOL_POSTURA, tol_altura=TOL_ALTURA):
    """
    Errores concretos, en el lenguaje del dojang.

    Todo se expresa COMPARANDO con la referencia en vez de contra un valor
    absoluto: el alumno y la referencia pasan por la misma cadena de deteccion,
    asi que la comparacion es fiable aunque la medida absoluta no lo sea.
    """
    out = []
    fiable = min(m["fiabilidad_profundidad"], ref["fiabilidad_profundidad"]) >= MIN_FIABILIDAD

    d = m["separacion_pies_hombros"] - ref["separacion_pies_hombros"]
    if fiable and abs(d) > tol_postura:
        out.append("Postura %s: los pies te quedan a %.0f cm y en el patron "
                   "estan a %.0f cm."
                   % ("demasiado corta" if d < 0 else "demasiado larga",
                      m["separacion_pies_cm"], ref["separacion_pies_cm"]))

    # La apertura lateral y el fondo se movian antes en mensajes propios, pero
    # los tres decian lo mismo con otras palabras. Se queda el de la separacion
    # de pies, que es el unico que da cifras que el maestro puede comprobar.

    d = m["altura_tecnica_ratio"] - ref["altura_tecnica_ratio"]
    if abs(d) > tol_altura:
        if m["altura_tecnica"] != ref["altura_tecnica"]:
            out.append("Tecnica ejecutada a la altura equivocada: sale %s y "
                       "deberia ser %s." % (m["altura_tecnica"], ref["altura_tecnica"]))
        else:
            out.append("Altura de la tecnica algo %s que la referencia."
                       % ("baja" if d < 0 else "alta"))

    return out


def feedback_from_scores(result):
    """Observaciones legibles: primero los errores concretos, luego los criterios."""
    comentarios = list(result.get("errores", []))

    desglose = result["desglose"]
    ordenado = sorted(desglose.items(), key=lambda kv: kv[1])
    for criterio, valor in ordenado[:2]:
        comentarios.append("Reforzar %s (%.0f/100)." % (ETIQUETAS.get(criterio, criterio), valor))
    mejor, valor = ordenado[-1]
    comentarios.append("Buen nivel en %s (%.0f/100)." % (ETIQUETAS.get(mejor, mejor), valor))

    return comentarios
