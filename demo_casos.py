#!/usr/bin/env python3
"""
demo_casos.py
Prepara los casos de prueba de la demo.

En la reunion, un cinturon negro va a intentar romper el sistema haciendo la
tecnica mal a proposito. Ensenar que el sistema DETECTA cada fallo convence
mucho mas que ensenar un 9 sobre 10.

Los casos se generan perturbando la referencia, asi que son reproducibles y no
dependen de haber grabado nada. Van a una carpeta aparte (Sesiones_demo/) y
llevan nombres explicitos de demostracion: NO son alumnos reales ni deben
mezclarse con las sesiones del dojang.

Antes de la reunion conviene sustituirlos por grabaciones de verdad -- que
alguien haga la tecnica bien, con la postura corta, con el bloqueo a otra
altura y con el brazo cambiado. Este script sirve para probar la cadena
completa mientras tanto.

    python demo_casos.py
    python panel.py --salida Informes/panel_demo.html
"""

import argparse
import os
import sys

import catalog
import features as F
import session
from pose_utils import resample
from scoring import estimate_tolerance, score_technique, variacion_suave

SALIDA = "Sesiones_demo"


def variacion(seq, sigma, semilla):
    """Ejecucion correcta, con la variacion normal entre dos repeticiones."""
    return variacion_suave(seq, sigma, semilla)


def mas_lenta(seq, factor):
    s = seq.copy()
    s.t = s.t * factor
    return resample(s, 30.0)


def construir_casos(tecnica):
    ref = tecnica.cargar_referencia()
    casos = [
        ("DEMO 1 - ejecucion correcta", variacion(ref, 0.012, 1)),
        ("DEMO 2 - correcta pero lenta", mas_lenta(variacion(ref, 0.012, 2), 1.8)),
        ("DEMO 3 - brazo cambiado", F.mirror_sequence(ref)),
    ]

    otra = next((t for t in catalog.cargar_catalogo()
                 if t.lista_para_evaluar and t.nombre != tecnica.nombre), None)
    if otra:
        casos.append(("DEMO 4 - tecnica equivocada (%s)" % otra.nombre,
                      otra.cargar_referencia()))
    return ref, casos


def main():
    ap = argparse.ArgumentParser(description="Genera los casos de prueba de la demo.")
    ap.add_argument("--tecnica", default="bakat palmok")
    ap.add_argument("--salida", default=SALIDA)
    args = ap.parse_args()

    tecnica = catalog.buscar(args.tecnica)
    print("Tecnica de la demo: %s\n" % tecnica.etiqueta)

    ref, casos = construir_casos(tecnica)
    tolerancia = estimate_tolerance(ref)

    print("  %-42s %6s   %s" % ("CASO", "NOTA", "QUE DETECTA"))
    print("  " + "-" * 86)

    for nombre, seq in casos:
        resultado = score_technique(seq, ref, tolerance=tolerancia)
        errores = resultado["errores"]
        detecta = errores[0][:44] if errores else "sin errores concretos"
        print("  %-42s %5.1f    %s" % (nombre, resultado["nota_10"], detecta))
        session.guardar(nombre, tecnica.nombre, resultado,
                        out_dir=args.salida, etiqueta=tecnica.etiqueta)

    print("\nSesiones de demostracion en %s/" % args.salida)
    print("Genera el panel con:")
    print("  python panel.py --salida Informes/panel_demo.html")
    return 0


if __name__ == "__main__":
    sys.exit(main())
