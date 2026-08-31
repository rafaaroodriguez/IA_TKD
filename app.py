#!/usr/bin/env python3
"""
app.py
Punto de entrada de la aplicacion: doble clic y a evaluar.

    IA_TKD.bat        (o)        python app.py

Recorrido completo sin tocar la linea de comandos: eliges alumno, eliges
tecnica, cuenta atras, se graba, sale la nota, el sabum-nim la ajusta si quiere
y se guarda. Al terminar se puede evaluar a otro o generar el panel de clase.

Los nombres de los alumnos salen de `Alumnos.txt` (uno por linea) y de las
sesiones ya guardadas. Conviene escribir ahi la lista de la clase con Notepad:
la entrada de texto de OpenCV no admite tildes ni enies, pero elegir de una
lista si, asi que un nombre escrito una vez en el fichero ya se puede
seleccionar siempre.
"""

import os
import sys
import traceback

import cv2
import numpy as np

import catalog
import live_capture as LC
import session
from pose_utils import calidad_captura
from scoring import score_technique

ALUMNOS_TXT = "Alumnos.txt"
REGISTRO_ERRORES = "error.log"

# Codigos de tecla. En Windows las flechas llegan por waitKeyEx con estos
# valores; en otras plataformas por waitKey con 82/84. Se aceptan los dos, mas
# w/s, porque una demo no se puede caer porque una flecha no responda.
ARRIBA = (2490368, 82, ord("w"), ord("W"))
ABAJO = (2621440, 84, ord("s"), ord("S"))
ENTRAR = (13, 10)
ESCAPE = (27,)
BORRAR = (8, 127)


CERRADA = -999   # el usuario ha cerrado la ventana con la X


def _tecla(intervalo_ms=30):
    """
    Espera una tecla SIN bloquear la ventana.

    Con `waitKeyEx(0)` Windows deja de recibir mensajes de la ventana y la
    marca como "No responde", aunque por dentro este perfectamente. Sondeando
    cada pocos milisegundos la ventana sigue viva, y de paso se detecta que el
    usuario la haya cerrado con la X, que con la espera bloqueante dejaba el
    programa colgado.
    """
    while True:
        k = cv2.waitKeyEx(intervalo_ms)
        if k != -1:
            return k if k > 255 else (k & 0xFF)
        try:
            if cv2.getWindowProperty(LC.VENTANA, cv2.WND_PROP_VISIBLE) < 1:
                return CERRADA
        except cv2.error:
            return CERRADA


def _lienzo(alto=560, ancho=940):
    return np.full((alto, ancho, 3), LC.FONDO, dtype=np.uint8)


def _cabecera(lienzo, titulo, ayuda=""):
    cv2.putText(lienzo, "TAEKWONDO IA", (40, 44),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, LC.AMBAR, 1)
    cv2.putText(lienzo, titulo, (40, 92),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, LC.BLANCO, 2)
    if ayuda:
        cv2.putText(lienzo, ayuda, (40, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, LC.GRIS, 1)


def _pie(lienzo, texto):
    cv2.putText(lienzo, texto, (40, lienzo.shape[0] - 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, LC.GRIS, 1)


# --------------------------------------------------------------------------
# Pantallas
# --------------------------------------------------------------------------

def elegir_de_lista(titulo, opciones, ayuda="", extra=None):
    """
    Menu vertical generico. Devuelve el indice elegido, o None si se cancela,
    o la cadena de `extra` si se pulsa su tecla.
    """
    seleccion = 0
    visibles = 9
    while True:
        lienzo = _lienzo()
        _cabecera(lienzo, titulo, ayuda)

        primero = max(0, min(seleccion - visibles // 2, len(opciones) - visibles))
        for fila, i in enumerate(range(primero, min(primero + visibles, len(opciones)))):
            y = 176 + fila * 40
            activa = (i == seleccion)
            if activa:
                cv2.rectangle(lienzo, (32, y - 26), (908, y + 11), (46, 46, 52), -1)
                cv2.rectangle(lienzo, (32, y - 26), (35, y + 11), LC.AMBAR, -1)
            cv2.putText(lienzo, opciones[i][:64], (52, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                        LC.AMBAR if activa else LC.BLANCO, 2 if activa else 1)

        if len(opciones) > visibles:
            cv2.putText(lienzo, "%d / %d" % (seleccion + 1, len(opciones)),
                        (830, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.45, LC.GRIS, 1)

        _pie(lienzo, extra[1] if extra else "ENTER para elegir   |   ESC para salir")
        cv2.imshow(LC.VENTANA, lienzo)

        k = _tecla()
        if k in ENTRAR:
            return seleccion
        if k in ESCAPE or k == CERRADA:
            return None
        if extra and k in (ord(extra[0]), ord(extra[0].upper())):
            return extra[0]
        if k in ARRIBA:
            seleccion = (seleccion - 1) % len(opciones)
        if k in ABAJO:
            seleccion = (seleccion + 1) % len(opciones)


def escribir_nombre():
    """Entrada de texto. Solo ASCII: OpenCV no da bien tildes ni enies."""
    texto = ""
    while True:
        lienzo = _lienzo(420)
        _cabecera(lienzo, "Nombre del alumno",
                  "Sin tildes ni enies. Para escribirlos, anadelos a Alumnos.txt")

        cv2.rectangle(lienzo, (40, 180), (900, 240), (46, 46, 52), -1)
        cv2.putText(lienzo, texto or "_", (58, 220),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, LC.BLANCO, 2)

        _pie(lienzo, "ENTER para continuar   |   ESC para volver")
        cv2.imshow(LC.VENTANA, lienzo)

        k = _tecla()
        if k in ESCAPE or k == CERRADA:
            return None
        if k in ENTRAR:
            if texto.strip():
                return texto.strip()
        elif k in BORRAR:
            texto = texto[:-1]
        elif 32 <= k < 127 and len(texto) < 28:
            texto += chr(k)


def pantalla_mensaje(titulo, lineas, color=None):
    lienzo = _lienzo(400)
    _cabecera(lienzo, titulo)
    y = 190
    for linea in lineas:
        cv2.putText(lienzo, linea, (40, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    color or LC.GRIS, 1)
        y += 30
    _pie(lienzo, "Cualquier tecla para continuar")
    cv2.imshow(LC.VENTANA, lienzo)
    _tecla()


# --------------------------------------------------------------------------
# Datos
# --------------------------------------------------------------------------

def lista_alumnos():
    """De Alumnos.txt y de las sesiones ya guardadas, sin repetir."""
    nombres = []
    if os.path.exists(ALUMNOS_TXT):
        with open(ALUMNOS_TXT, encoding="utf-8") as f:
            nombres = [l.strip() for l in f if l.strip() and not l.startswith("#")]

    vistos = {n.lower() for n in nombres}
    for registro in session.listar():
        nombre = registro.get("alumno", "").strip()
        if nombre and nombre.lower() not in vistos:
            nombres.append(nombre)
            vistos.add(nombre.lower())

    return sorted(nombres, key=str.lower)


def recordar_alumno(nombre):
    """Anade un alumno nuevo a Alumnos.txt para que salga en la lista."""
    existentes = {n.lower() for n in lista_alumnos()}
    if nombre.lower() in existentes:
        return
    with open(ALUMNOS_TXT, "a", encoding="utf-8") as f:
        f.write(nombre + "\n")


# --------------------------------------------------------------------------
# Flujo
# --------------------------------------------------------------------------

def una_evaluacion(camera, segundos, cuenta_atras):
    """Un ciclo completo. Devuelve False si el usuario quiere salir."""
    alumnos = lista_alumnos()
    opciones = alumnos + ["+  Alumno nuevo"]
    elegido = elegir_de_lista(
        "Quien va a entrenar", opciones,
        "Flechas para moverte" if alumnos else "Todavia no hay alumnos guardados")

    if elegido is None:
        return False
    if elegido == len(alumnos):
        alumno = escribir_nombre()
        if not alumno:
            return True
        recordar_alumno(alumno)
    else:
        alumno = alumnos[elegido]

    tecnicas = [t for t in catalog.cargar_catalogo() if t.lista_para_evaluar]
    if not tecnicas:
        pantalla_mensaje("No hay tecnicas preparadas",
                         ["Deja los videos en Videos/ y ejecuta rebuild_references.py"],
                         LC.ROJO)
        return False

    etiquetas = [t.nombre + ("" if t.fiable else "   (patron poco fiable)")
                 for t in tecnicas]
    i = elegir_de_lista("Que vas a hacer, %s" % alumno, etiquetas)
    if i is None:
        return True
    tecnica = tecnicas[i]

    pantalla_mensaje(
        "Preparado",
        ["Tecnica: %s" % tecnica.nombre,
         "",
         "Colocate de cuerpo entero y con sitio para la postura.",
         "Tienes %d segundos de cuenta atras y %d de grabacion." % (cuenta_atras, segundos),
         "No hace falta tocar el teclado: se para sola."],
        LC.VERDE)

    seq_ref = tecnica.cargar_referencia()
    seq, frames = LC.capturar(camera=camera, mostrar=True, cuenta_atras=cuenta_atras,
                              max_segundos=segundos, parar_sola=True)

    if seq is None:
        pantalla_mensaje("No se ha grabado nada",
                         ["Revisa que la camara este conectada."], LC.ROJO)
        return True

    sirve, motivo = calidad_captura(seq)
    if not sirve:
        LC.pantalla_no_evaluable(alumno, tecnica, motivo)
        return True

    resultado = score_technique(seq, tecnica.cargar_referencias())
    nota_maestro = LC.revisar_con_sabum(alumno, tecnica, resultado, frames, seq, seq_ref)

    ruta = session.guardar(alumno, tecnica.nombre, resultado,
                           etiqueta=tecnica.etiqueta, secuencia=seq)
    if nota_maestro is not None:
        session.corregir(ruta, nota_maestro, sabum="sabum-nim")

    siguiente = elegir_de_lista(
        "Guardado",
        ["Evaluar a otro alumno", "Generar el panel de clase y salir", "Salir"],
        "%s  -  %s  -  %.1f / 10" % (alumno, tecnica.nombre,
                                     nota_maestro if nota_maestro is not None
                                     else resultado["nota_10"]))

    if siguiente == 1:
        import panel
        salida = panel.SALIDA
        os.makedirs(os.path.dirname(salida) or ".", exist_ok=True)
        por_alumno, validas, antiguas = panel.agrupar(session.listar())
        with open(salida, "w", encoding="utf-8") as f:
            f.write(panel.construir_html(por_alumno, validas, antiguas,
                                         session.desviacion_del_sistema()))
        import webbrowser
        webbrowser.open("file://" + os.path.abspath(salida))
        return False

    return siguiente == 0


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Aplicacion de evaluacion.")
    ap.add_argument("--camera", default="0", help="Indice de webcam o URL rtsp://")
    ap.add_argument("--segundos", type=int, default=10)
    ap.add_argument("--countdown", type=int, default=5)
    args = ap.parse_args()

    try:
        camera = int(args.camera)
    except ValueError:
        camera = args.camera

    try:
        while una_evaluacion(camera, args.segundos, args.countdown):
            pass
    finally:
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception:
        # Arrancando con pythonw no hay consola donde ver la traza, asi que se
        # deja en un fichero: un fallo silencioso el dia de la demo es lo peor
        # que puede pasar.
        with open(REGISTRO_ERRORES, "w", encoding="utf-8") as f:
            f.write(traceback.format_exc())
        try:
            pantalla_mensaje("Ha ocurrido un error",
                             ["Los detalles estan en %s" % REGISTRO_ERRORES],
                             LC.ROJO)
        except Exception:
            pass
        raise
