"""
session.py
Guarda, lee y corrige las sesiones de evaluacion.

La correccion del sabum-nim es la pieza central: el sistema PROPONE una nota y
el maestro tiene la ultima palabra. Su correccion se guarda junto a la
propuesta, nunca la sobreescribe. Eso da tres cosas a la vez:

  - la autoridad se queda donde tiene que estar, con el maestro
  - el alumno recibe la nota de su maestro, no la de una maquina
  - y se acumulan los datos con los que despues se pueden ajustar los pesos
    para que la nota automatica se parezca a su criterio (ver calibrar())
"""

import glob
import json
import os
from datetime import datetime

import ficha as modulo_ficha

SESIONES_DIR = "Sesiones"


def _nombre_seguro(texto):
    return "".join(c if c.isalnum() else "_" for c in texto)


def guardar(alumno, tecnica, resultado, out_dir=SESIONES_DIR, etiqueta=None,
            secuencia=None, anonima=True):
    """
    Guarda una sesion nueva y devuelve su ruta.

    Si se pasa `secuencia`, se guarda tambien la captura de pose junto al JSON.
    Ocupa poco (unos cientos de KB) y es la diferencia entre poder diagnosticar
    por que una nota salio rara y tener que adivinarlo desde una captura de
    pantalla. Las sesiones antiguas no la tenian y por eso no se pudieron
    recalcular al cambiar el motor.
    """
    os.makedirs(out_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    registro = {
        "alumno": alumno,
        "tecnica": tecnica,
        "tecnica_etiqueta": etiqueta or tecnica,
        "fecha": ts,
        "correccion_sabum": None,
    }
    registro.update(resultado)

    ruta = os.path.join(out_dir, _nombre_seguro("%s_%s_%s" % (alumno, tecnica, ts)) + ".json")
    if secuencia is not None:
        npz = ruta[:-5] + ".npz"
        secuencia.save(npz)
        registro["captura"] = os.path.basename(npz)

        # Ficha anonima: solo las direcciones de los huesos, que son la
        # tecnica. Sin longitudes, sin estatura y sin centimetros, o sea sin la
        # persona. Es la que se le puede ensenar al alumno y la que podria
        # viajar algun dia a un servidor; el .npz de arriba, no.
        if anonima:
            f = ruta[:-5] + ".ficha.json"
            modulo_ficha.guardar(modulo_ficha.construir(secuencia, resultado), f)
            registro["ficha"] = os.path.basename(f)

    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(registro, f, indent=2, ensure_ascii=False)
    return ruta


def leer(ruta):
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)


def listar(out_dir=SESIONES_DIR):
    """
    Todas las sesiones legibles, de la mas reciente a la mas antigua.

    Se excluyen los `.ficha.json`, que tambien encajan con `*.json`: si se
    cuelan, cada sesion se cuenta dos veces y ademas aparece un alumno fantasma
    llamado "Sin nombre", porque la ficha es anonima y no lleva el nombre.
    """
    sesiones = []
    rutas = [r for r in glob.glob(os.path.join(out_dir, "*.json"))
             if not r.endswith(".ficha.json")]
    for ruta in sorted(rutas, reverse=True):
        try:
            registro = leer(ruta)
        except (ValueError, OSError):
            continue  # sesiones del formato viejo o ficheros corruptos
        registro["_ruta"] = ruta
        sesiones.append(registro)
    return sesiones


def corregir(ruta, nota_10, observacion="", sabum=""):
    """
    Aplica la correccion del maestro SIN borrar la propuesta automatica.
    Guardar las dos es lo que permite medir despues cuanto se equivoca el
    sistema y en que direccion.
    """
    registro = leer(ruta)
    registro["correccion_sabum"] = {
        "nota_10": round(float(nota_10), 1),
        "observacion": observacion,
        "sabum": sabum,
        "fecha": datetime.now().strftime("%Y%m%d_%H%M%S"),
    }
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(registro, f, indent=2, ensure_ascii=False)
    return registro


def nota_final(registro):
    """La nota que vale: la del maestro si la hay, si no la propuesta."""
    correccion = registro.get("correccion_sabum")
    if correccion and correccion.get("nota_10") is not None:
        return float(correccion["nota_10"]), True
    return float(registro.get("nota_10", 0.0)), False


def desviacion_del_sistema(out_dir=SESIONES_DIR):
    """
    Cuanto se separa la nota automatica del criterio del maestro, sobre las
    sesiones que el ha corregido. Es el dato que dice si el sistema esta
    calibrado, y la base para ajustar los pesos cuando haya suficientes.
    """
    pares = []
    for registro in listar(out_dir):
        correccion = registro.get("correccion_sabum")
        if correccion and correccion.get("nota_10") is not None:
            pares.append((float(registro.get("nota_10", 0.0)),
                          float(correccion["nota_10"])))

    if not pares:
        return {"n": 0, "sesgo": None, "error_medio": None, "suficientes": False}

    difs = [maestro - auto for auto, maestro in pares]
    return {
        "n": len(pares),
        "sesgo": round(sum(difs) / len(difs), 2),
        "error_medio": round(sum(abs(d) for d in difs) / len(difs), 2),
        "suficientes": len(pares) >= 20,
    }
