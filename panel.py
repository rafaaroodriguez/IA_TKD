#!/usr/bin/env python3
"""
panel.py
Genera el panel de clase en HTML a partir de las sesiones guardadas.

    python panel.py                 -> Informes/panel.html
    python panel.py --abrir         -> lo abre en el navegador

Se genera como HTML y no como ventana de OpenCV a proposito: se abre en el
movil del sabum-nim, se puede ensenar en una reunion y se puede mandar por
mensaje sin instalar nada.

Ojo con las sesiones antiguas: las que no llevan nota_10 se calificaron con el
motor viejo, el que no discriminaba (daba 28.6 al ruido aleatorio). No se
pueden recalcular porque solo guardaban las notas, no las poses, y los videos
de aquellas capturas no existen. Se cuentan aparte y no entran en el panel:
mezclarlas falsearia el progreso de los alumnos.
"""

import argparse
import html
import os
import sys
import webbrowser
from collections import defaultdict

import session

SALIDA = os.path.join("Informes", "panel.html")


def _clase(nota):
    return "bien" if nota >= 7.5 else ("medio" if nota >= 5.0 else "flojo")


def _fecha_legible(ts):
    if len(ts) >= 15:
        return "%s/%s/%s %s:%s" % (ts[6:8], ts[4:6], ts[0:4], ts[9:11], ts[11:13])
    return ts


def agrupar(sesiones):
    """Agrupa por alumno, descartando las del formato antiguo."""
    validas, antiguas = [], 0
    for s in sesiones:
        if "nota_10" not in s:
            antiguas += 1
            continue
        validas.append(s)

    por_alumno = defaultdict(list)
    for s in validas:
        por_alumno[s.get("alumno", "Sin nombre")].append(s)
    for lista in por_alumno.values():
        lista.sort(key=lambda s: s.get("fecha", ""))
    return por_alumno, validas, antiguas


def errores_frecuentes(sesiones, tope=6):
    cuenta = defaultdict(int)
    for s in sesiones:
        for e in s.get("errores", []):
            # agrupa por el enunciado, sin las cifras concretas
            cuenta[e.split(":")[0].strip()] += 1
    return sorted(cuenta.items(), key=lambda kv: -kv[1])[:tope]


def _tendencia(notas):
    """Compara la media de las dos ultimas con la de las anteriores."""
    if len(notas) < 3:
        return "", "nuevo"
    recientes = sum(notas[-2:]) / 2
    previas = sum(notas[:-2]) / len(notas[:-2])
    d = recientes - previas
    if d > 0.5:
        return "+%.1f" % d, "sube"
    if d < -0.5:
        return "%.1f" % d, "baja"
    return "=", "estable"


def construir_html(por_alumno, validas, antiguas, desviacion):
    filas_alumnos = []
    for alumno, sesiones in sorted(por_alumno.items()):
        notas = [session.nota_final(s)[0] for s in sesiones]
        media = sum(notas) / len(notas)
        ultima = notas[-1]
        flecha, estado = _tendencia(notas)
        corregidas = sum(1 for s in sesiones if s.get("correccion_sabum"))

        barras = "".join(
            '<span class="barra %s" style="height:%d%%" title="%s: %.1f"></span>'
            % (_clase(n), max(8, int(n * 10)), _fecha_legible(s.get("fecha", "")), n)
            for n, s in zip(notas, sesiones))

        filas_alumnos.append("""
        <tr>
          <td class="nombre">%s</td>
          <td><span class="nota %s">%.1f</span></td>
          <td>%.1f</td>
          <td class="tend %s">%s</td>
          <td>%d</td>
          <td>%d</td>
          <td class="spark">%s</td>
        </tr>""" % (html.escape(alumno), _clase(ultima), ultima, media,
                    estado, flecha or "&mdash;", len(sesiones), corregidas, barras))

    errores = errores_frecuentes(validas)
    lista_errores = "".join(
        '<li><span class="cuenta">%d</span> %s</li>' % (n, html.escape(e))
        for e, n in errores) or "<li class=vacio>Ningun error recurrente registrado.</li>"

    if desviacion["n"] == 0:
        calibracion = ("Todavia no hay ninguna nota corregida por el sabum-nim. "
                       "Sus correcciones son las que permiten ajustar el sistema a su criterio.")
    else:
        calibracion = (
            "El sabum-nim ha corregido <b>%d</b> notas. De media pone <b>%+.1f</b> "
            "puntos respecto al sistema (desviacion media %.1f). %s"
            % (desviacion["n"], desviacion["sesgo"], desviacion["error_medio"],
               "Ya hay suficientes para reajustar los pesos."
               if desviacion["suficientes"]
               else "Con 20 correcciones se pueden reajustar los pesos."))

    aviso_antiguas = ""
    if antiguas:
        aviso_antiguas = (
            '<p class="aviso">Se han dejado fuera <b>%d</b> sesiones del formato '
            'antiguo: se calificaron con el motor anterior, que no discriminaba, '
            'y no se pueden recalcular porque solo guardaban las notas.</p>' % antiguas)

    total_notas = [session.nota_final(s)[0] for s in validas]
    media_clase = sum(total_notas) / len(total_notas) if total_notas else 0.0

    return """<!doctype html>
<html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Panel de clase</title>
<style>
  :root {
    --fondo:#faf9f7; --panel:#fff; --texto:#1c1c1e; --suave:#6b6b70;
    --linea:#e5e3df; --bien:#2e9e5b; --medio:#d99400; --flojo:#d1483f; --acento:#c8102e;
  }
  @media (prefers-color-scheme: dark) {
    :root { --fondo:#131315; --panel:#1c1c1f; --texto:#ececee; --suave:#9a9aa0;
            --linea:#2c2c31; --bien:#4cc47c; --medio:#e8ab2e; --flojo:#e8635a; }
  }
  * { box-sizing:border-box; }
  body { margin:0; padding:24px; background:var(--fondo); color:var(--texto);
         font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; }
  .envoltorio { max-width:1000px; margin:0 auto; }
  h1 { font-size:24px; margin:0 0 4px; letter-spacing:-.02em; }
  .sub { color:var(--suave); margin:0 0 24px; font-size:14px; }
  .tarjetas { display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr));
              gap:12px; margin-bottom:24px; }
  .tarjeta { background:var(--panel); border:1px solid var(--linea); border-radius:10px;
             padding:16px; }
  .tarjeta .valor { font-size:28px; font-weight:600; letter-spacing:-.02em; }
  .tarjeta .etiqueta { color:var(--suave); font-size:12px; text-transform:uppercase;
                       letter-spacing:.04em; margin-top:2px; }
  section { background:var(--panel); border:1px solid var(--linea); border-radius:10px;
            padding:18px; margin-bottom:18px; }
  section h2 { font-size:13px; text-transform:uppercase; letter-spacing:.06em;
               color:var(--suave); margin:0 0 14px; }
  .scroll { overflow-x:auto; }
  table { width:100%%; border-collapse:collapse; font-size:14px; min-width:620px; }
  th { text-align:left; font-weight:500; color:var(--suave); font-size:12px;
       text-transform:uppercase; letter-spacing:.04em; padding:0 10px 8px 0; }
  td { padding:10px 10px 10px 0; border-top:1px solid var(--linea); }
  .nombre { font-weight:500; }
  .nota { font-weight:600; padding:2px 8px; border-radius:5px; color:#fff; }
  .nota.bien{background:var(--bien)} .nota.medio{background:var(--medio)}
  .nota.flojo{background:var(--flojo)}
  .tend { font-variant-numeric:tabular-nums; }
  .tend.sube{color:var(--bien)} .tend.baja{color:var(--flojo)} .tend.estable{color:var(--suave)}
  .spark { display:flex; align-items:flex-end; gap:3px; height:36px; }
  .barra { width:7px; border-radius:2px 2px 0 0; display:block; }
  .barra.bien{background:var(--bien)} .barra.medio{background:var(--medio)}
  .barra.flojo{background:var(--flojo)}
  ul { margin:0; padding:0; list-style:none; }
  li { padding:7px 0; border-top:1px solid var(--linea); font-size:14px; }
  li:first-child { border-top:none; }
  .cuenta { display:inline-block; min-width:24px; font-weight:600; color:var(--acento); }
  .vacio, .aviso { color:var(--suave); font-size:13px; }
  .aviso { border-left:3px solid var(--medio); padding-left:12px; margin:16px 0 0; }
  footer { color:var(--suave); font-size:12px; text-align:center; margin-top:28px; }
</style></head><body><div class="envoltorio">

<h1>Panel de clase</h1>
<p class="sub">Generado a partir de %(n_sesiones)d sesiones evaluadas</p>

<div class="tarjetas">
  <div class="tarjeta"><div class="valor">%(n_alumnos)d</div><div class="etiqueta">Alumnos</div></div>
  <div class="tarjeta"><div class="valor">%(n_sesiones)d</div><div class="etiqueta">Sesiones</div></div>
  <div class="tarjeta"><div class="valor">%(media).1f</div><div class="etiqueta">Media de clase</div></div>
  <div class="tarjeta"><div class="valor">%(n_corregidas)d</div><div class="etiqueta">Notas corregidas</div></div>
</div>

<section>
  <h2>Alumnos</h2>
  <div class="scroll">
  <table>
    <tr><th>Alumno</th><th>Ultima</th><th>Media</th><th>Tendencia</th>
        <th>Sesiones</th><th>Corregidas</th><th>Evolucion</th></tr>
    %(filas)s
  </table>
  </div>
</section>

<section>
  <h2>Lo que mas falla en la clase</h2>
  <ul>%(errores)s</ul>
</section>

<section>
  <h2>Ajuste al criterio del sabum-nim</h2>
  <p style="margin:0;font-size:14px">%(calibracion)s</p>
  %(aviso)s
</section>

<footer>IA_TKD &middot; el sistema propone, el sabum-nim decide</footer>
</div></body></html>""" % {
        "n_alumnos": len(por_alumno),
        "n_sesiones": len(validas),
        "media": media_clase,
        "n_corregidas": desviacion["n"],
        "filas": "".join(filas_alumnos) or '<tr><td colspan="7" class="vacio">Sin sesiones.</td></tr>',
        "errores": lista_errores,
        "calibracion": calibracion,
        "aviso": aviso_antiguas,
    }


def main():
    ap = argparse.ArgumentParser(description="Genera el panel de clase en HTML.")
    ap.add_argument("--salida", default=SALIDA)
    ap.add_argument("--sesiones", default=session.SESIONES_DIR,
                    help="Carpeta de sesiones a resumir")
    ap.add_argument("--abrir", action="store_true", help="Abrirlo en el navegador")
    args = ap.parse_args()

    sesiones = session.listar(args.sesiones)
    por_alumno, validas, antiguas = agrupar(sesiones)
    desviacion = session.desviacion_del_sistema(args.sesiones)

    os.makedirs(os.path.dirname(args.salida) or ".", exist_ok=True)
    with open(args.salida, "w", encoding="utf-8") as f:
        f.write(construir_html(por_alumno, validas, antiguas, desviacion))

    print("Panel generado: %s" % args.salida)
    print("  %d alumnos, %d sesiones evaluadas" % (len(por_alumno), len(validas)))
    if antiguas:
        print("  %d sesiones del formato antiguo excluidas" % antiguas)

    if args.abrir:
        webbrowser.open("file://" + os.path.abspath(args.salida))
    return 0


if __name__ == "__main__":
    sys.exit(main())
