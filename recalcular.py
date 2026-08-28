#!/usr/bin/env python3
"""
recalcular.py
Vuelve a puntuar las sesiones guardadas con el motor actual.

    python recalcular.py             # solo informa, no toca nada
    python recalcular.py --aplicar   # escribe las notas nuevas

Hace falta porque el motor cambia: una sesion puntuada con una version anterior
no es comparable con una de ahora, y mezclarlas en el panel falsea el progreso
del alumno. Las sesiones que guardaron su captura de pose se pueden recalcular;
las anteriores a esa mejora, no, y se listan aparte.

La correccion del sabum-nim NUNCA se toca: es un dato humano, no una salida del
sistema.
"""

import argparse
import json
import os
import sys

import catalog
import session
from pose_utils import PoseSequence
from scoring import score_technique


def _referencias_de(nombre_tecnica):
    """Localiza en el catalogo las referencias de una tecnica ya evaluada."""
    try:
        return catalog.buscar(nombre_tecnica).cargar_referencias()
    except LookupError:
        return None


def main():
    ap = argparse.ArgumentParser(description="Repuntua las sesiones guardadas.")
    ap.add_argument("--aplicar", action="store_true",
                    help="Escribe las notas nuevas (por defecto solo informa)")
    ap.add_argument("--sesiones", default=session.SESIONES_DIR)
    args = ap.parse_args()

    registros = session.listar(args.sesiones)
    if not registros:
        print("No hay sesiones en %s/" % args.sesiones)
        return 0

    recalculables, sin_captura, sin_tecnica = [], [], []
    for registro in registros:
        if "captura" not in registro:
            sin_captura.append(registro)
            continue
        npz = os.path.join(args.sesiones, registro["captura"])
        if not os.path.exists(npz):
            sin_captura.append(registro)
            continue
        recalculables.append((registro, npz))

    print("%d sesiones: %d recalculables, %d sin captura guardada\n"
          % (len(registros), len(recalculables), len(sin_captura)))

    cache = {}
    cambios = []
    for registro, npz in recalculables:
        tecnica = registro.get("tecnica", "")
        if tecnica not in cache:
            cache[tecnica] = _referencias_de(tecnica)
        referencias = cache[tecnica]
        if referencias is None:
            sin_tecnica.append(registro)
            continue

        nuevo = score_technique(PoseSequence.load(npz), referencias)
        cambios.append((registro, nuevo))

    if cambios:
        print("  %-8s %-34s %8s %8s" % ("ALUMNO", "TECNICA", "ANTES", "AHORA"))
        print("  " + "-" * 62)
        for registro, nuevo in sorted(cambios, key=lambda c: c[0].get("fecha", "")):
            print("  %-8s %-34s %8.1f %8.1f"
                  % (registro.get("alumno", "?")[:8], registro.get("tecnica", "?")[:34],
                     registro.get("nota_10", 0.0), nuevo["nota_10"]))

    if sin_captura:
        print("\n  Sin captura guardada, no se pueden recalcular (%d):" % len(sin_captura))
        for registro in sin_captura[:10]:
            print("    %s  %s  nota %s"
                  % (registro.get("alumno", "?"), registro.get("fecha", "?"),
                     registro.get("nota_10", "-")))
        if len(sin_captura) > 10:
            print("    ... y %d mas" % (len(sin_captura) - 10))
        print("    Son de antes de que se guardaran las poses. Conviene borrarlas")
        print("    si se van a mezclar con notas del motor actual.")

    if sin_tecnica:
        print("\n  Su tecnica ya no esta en el catalogo (%d):" % len(sin_tecnica))
        for registro in sin_tecnica:
            print("    %s  %s" % (registro.get("alumno", "?"), registro.get("tecnica", "?")))

    if not args.aplicar:
        print("\nNo se ha escrito nada. Usa --aplicar para guardar las notas nuevas.")
        return 0

    for registro, nuevo in cambios:
        ruta = registro["_ruta"]
        actual = session.leer(ruta)
        # la correccion del maestro se conserva: es un dato humano
        correccion = actual.get("correccion_sabum")
        actual.update(nuevo)
        actual["correccion_sabum"] = correccion
        with open(ruta, "w", encoding="utf-8") as f:
            json.dump(actual, f, indent=2, ensure_ascii=False)

    print("\n%d sesiones actualizadas." % len(cambios))
    return 0


if __name__ == "__main__":
    sys.exit(main())
