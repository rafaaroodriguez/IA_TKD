#!/usr/bin/env python3
"""
panel.py
Panel del gimnasio: la clase entera, cada alumno y su mejoria.

    python panel.py --abrir

Sale un HTML autonomo con tres vistas:

    Clase    todos los alumnos, su ultima nota, su media y su tendencia
    Alumno   su historial, la evolucion de la nota y sus errores repetidos
    Mejoria  la MISMA tecnica, la primera vez y la ultima, animadas a la vez

La tercera es la que de verdad ensena el progreso: una nota que sube de 6.1 a
8.3 es un numero, pero ver las dos ejecuciones una al lado de la otra se
entiende sin explicar nada.

Se genera como fichero y no como ventana porque se abre en el movil del
sabum-nim y se puede mandar por mensaje. Cuando exista el area de clientes,
estas mismas vistas se llevan a React: los datos ya viajan como JSON.

Ojo con las sesiones antiguas: las que no llevan nota_10 se calificaron con un
motor anterior que no discriminaba. No se pueden recalcular porque solo
guardaban las notas, asi que se cuentan aparte y no entran: mezclarlas
falsearia el progreso.
"""

import argparse
import html
import json
import os
import sys
import webbrowser
from collections import defaultdict

import esqueleto
import ficha as modulo_ficha
import session

SALIDA = os.path.join("Informes", "panel.html")
ANCHO_FIGURA, ALTO_FIGURA = 300, 300


# --------------------------------------------------------------------------
# Datos
# --------------------------------------------------------------------------

def _clase_nota(n):
    return "bien" if n >= 7.5 else ("medio" if n >= 5.0 else "flojo")


def _fecha_legible(ts):
    if len(ts) >= 15:
        return "%s/%s/%s" % (ts[6:8], ts[4:6], ts[0:4])
    return ts


def agrupar(sesiones):
    """Agrupa por alumno, apartando las del formato antiguo."""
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
            cuenta[e.split(":")[0].strip()] += 1
    return sorted(cuenta.items(), key=lambda kv: -kv[1])[:tope]


def _tendencia(notas):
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


def _cargar_dibujo(registro, dir_sesiones):
    """Datos de dibujo de una sesion, si guardo su ficha anonima."""
    nombre = registro.get("ficha")
    if not nombre:
        return None
    ruta = os.path.join(dir_sesiones, nombre)
    if not os.path.exists(ruta):
        return None
    try:
        return esqueleto.datos_para_dibujar(
            modulo_ficha.cargar(ruta), ANCHO_FIGURA, ALTO_FIGURA)
    except (ValueError, KeyError, OSError):
        return None


def construir_datos(por_alumno, dir_sesiones):
    """
    Estructura que se incrusta en la pagina.

    Solo se incrusta el dibujo de la PRIMERA y la ULTIMA ejecucion de cada
    tecnica, que son las que compara la vista de mejoria. Incrustarlas todas
    haria crecer el fichero sin limite segun el gimnasio use el sistema; las
    demas se pueden abrir con visor.py cuando haga falta.
    """
    salida = {}
    for alumno, sesiones in por_alumno.items():
        por_tecnica = defaultdict(list)
        for i, s in enumerate(sesiones):
            por_tecnica[s.get("tecnica", "?")].append(i)

        comparaciones = {}
        for tecnica, indices in por_tecnica.items():
            if len(indices) < 2:
                continue
            primera, ultima = sesiones[indices[0]], sesiones[indices[-1]]
            da, db = (_cargar_dibujo(primera, dir_sesiones),
                      _cargar_dibujo(ultima, dir_sesiones))
            if not da or not db:
                continue
            comparaciones[tecnica] = {
                "primera": {"fecha": _fecha_legible(primera.get("fecha", "")),
                            "nota": session.nota_final(primera)[0], "dibujo": da},
                "ultima": {"fecha": _fecha_legible(ultima.get("fecha", "")),
                           "nota": session.nota_final(ultima)[0], "dibujo": db},
            }

        salida[alumno] = {
            "sesiones": [{
                "fecha": _fecha_legible(s.get("fecha", "")),
                "tecnica": s.get("tecnica", "?"),
                "nota": session.nota_final(s)[0],
                "corregida": bool(s.get("correccion_sabum")),
                "errores": s.get("errores", []),
                "desglose": s.get("desglose", {}),
            } for s in sesiones],
            "comparaciones": comparaciones,
        }
    return salida


# --------------------------------------------------------------------------
# Pagina
# --------------------------------------------------------------------------

def _filas_alumnos(por_alumno):
    filas = []
    for alumno, sesiones in sorted(por_alumno.items()):
        notas = [session.nota_final(s)[0] for s in sesiones]
        flecha, estado = _tendencia(notas)
        corregidas = sum(1 for s in sesiones if s.get("correccion_sabum"))
        barras = "".join(
            '<span class="barra %s" style="height:%d%%" title="%s: %.1f"></span>'
            % (_clase_nota(n), max(8, int(n * 10)), _fecha_legible(s.get("fecha", "")), n)
            for n, s in zip(notas, sesiones))

        filas.append(
            '<tr tabindex="0" role="button" data-alumno="%s">'
            '<td class="nombre">%s</td>'
            '<td><span class="nota %s">%.1f</span></td><td>%.1f</td>'
            '<td class="tend %s">%s</td><td>%d</td><td>%d</td>'
            '<td class="spark">%s</td></tr>'
            % (html.escape(alumno, quote=True), html.escape(alumno),
               _clase_nota(notas[-1]), notas[-1], sum(notas) / len(notas),
               estado, flecha or "&mdash;", len(sesiones), corregidas, barras))
    return "".join(filas)


def construir_html(por_alumno, validas, antiguas, desviacion, datos):
    errores = errores_frecuentes(validas)
    lista_errores = "".join(
        '<li><span class="cuenta">%d</span> %s</li>' % (n, html.escape(e))
        for e, n in errores) or '<li class="vacio">Ningun error recurrente.</li>'

    if desviacion["n"] == 0:
        calibracion = ("Todavia no hay ninguna nota corregida por el sabum-nim. "
                       "Sus correcciones son las que ajustan el sistema a su criterio.")
    else:
        calibracion = (
            "El sabum-nim ha corregido <b>%d</b> notas. De media pone <b>%+.1f</b> "
            "puntos respecto al sistema (desviacion media %.1f). %s"
            % (desviacion["n"], desviacion["sesgo"], desviacion["error_medio"],
               "Ya hay suficientes para reajustar los pesos."
               if desviacion["suficientes"]
               else "Con 20 correcciones se pueden reajustar los pesos."))

    aviso = ""
    if antiguas:
        aviso = ('<p class="aviso">Se han dejado fuera <b>%d</b> sesiones de un '
                 'formato anterior: se calificaron con un motor que no '
                 'discriminaba y no se pueden recalcular.</p>' % antiguas)

    notas = [session.nota_final(s)[0] for s in validas]

    return _PLANTILLA % {
        "n_alumnos": len(por_alumno),
        "n_sesiones": len(validas),
        "media": sum(notas) / len(notas) if notas else 0.0,
        "n_corregidas": desviacion["n"],
        "filas": _filas_alumnos(por_alumno) or
                 '<tr><td colspan="7" class="vacio">Todavia no hay sesiones.</td></tr>',
        "errores": lista_errores,
        "calibracion": calibracion,
        "aviso": aviso,
        "datos": json.dumps(datos, ensure_ascii=False),
        "js_dibujo": esqueleto.JS_DIBUJO,
        "ancho": ANCHO_FIGURA,
        "alto": ALTO_FIGURA,
    }


_PLANTILLA = """<!doctype html>
<html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Panel del gimnasio</title>
<style>
 :root{--fondo:#faf9f7;--panel:#fff;--texto:#1c1c1e;--suave:#6b6b70;--linea:#e5e3df;
       --bien:#2e9e5b;--medio:#d99400;--flojo:#d1483f;--acento:#c8102e;--lienzo:#f0eeea}
 @media (prefers-color-scheme:dark){:root{--fondo:#131315;--panel:#1c1c1f;--texto:#ececee;
       --suave:#9a9aa0;--linea:#2c2c31;--bien:#4cc47c;--medio:#e8ab2e;--flojo:#e8635a;
       --lienzo:#141418}}
 *{box-sizing:border-box}
 body{margin:0;padding:24px;background:var(--fondo);color:var(--texto);
      font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
 .envoltorio{max-width:1000px;margin:0 auto}
 h1{font-size:24px;margin:0 0 4px;letter-spacing:-.02em}
 .sub{color:var(--suave);margin:0 0 24px;font-size:14px}
 .tarjetas{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));
           gap:12px;margin-bottom:24px}
 .tarjeta{background:var(--panel);border:1px solid var(--linea);border-radius:10px;padding:16px}
 .tarjeta .valor{font-size:28px;font-weight:600;letter-spacing:-.02em;
                 font-variant-numeric:tabular-nums}
 .tarjeta .etiqueta{color:var(--suave);font-size:12px;text-transform:uppercase;
                    letter-spacing:.04em;margin-top:2px}
 section{background:var(--panel);border:1px solid var(--linea);border-radius:10px;
         padding:18px;margin-bottom:18px}
 section h2{font-size:13px;text-transform:uppercase;letter-spacing:.06em;
            color:var(--suave);margin:0 0 14px}
 .scroll{overflow-x:auto}
 table{width:100%%;border-collapse:collapse;font-size:14px;min-width:620px}
 th{text-align:left;font-weight:500;color:var(--suave);font-size:12px;
    text-transform:uppercase;letter-spacing:.04em;padding:0 10px 8px 0}
 td{padding:10px 10px 10px 0;border-top:1px solid var(--linea)}
 tr[data-alumno]{cursor:pointer}
 tr[data-alumno]:hover td,tr[data-alumno]:focus-visible td{background:var(--lienzo)}
 .nombre{font-weight:500}
 .nota{font-weight:600;padding:2px 8px;border-radius:5px;color:#fff;
       font-variant-numeric:tabular-nums}
 .nota.bien{background:var(--bien)}.nota.medio{background:var(--medio)}
 .nota.flojo{background:var(--flojo)}
 .tend{font-variant-numeric:tabular-nums}
 .tend.sube{color:var(--bien)}.tend.baja{color:var(--flojo)}.tend.estable{color:var(--suave)}
 .spark{display:flex;align-items:flex-end;gap:3px;height:36px}
 .barra{width:7px;border-radius:2px 2px 0 0;display:block}
 .barra.bien{background:var(--bien)}.barra.medio{background:var(--medio)}
 .barra.flojo{background:var(--flojo)}
 ul{margin:0;padding:0;list-style:none}
 li{padding:7px 0;border-top:1px solid var(--linea);font-size:14px}
 li:first-child{border-top:none}
 .cuenta{display:inline-block;min-width:24px;font-weight:600;color:var(--acento)}
 .vacio,.aviso{color:var(--suave);font-size:13px}
 .aviso{border-left:3px solid var(--medio);padding-left:12px;margin:16px 0 0}
 footer{color:var(--suave);font-size:12px;text-align:center;margin-top:28px}

 /* --- vista de alumno --- */
 .oculto{display:none}
 .volver{background:none;border:1px solid var(--linea);border-radius:7px;
         color:var(--texto);font:inherit;font-size:13px;padding:7px 13px;cursor:pointer}
 .volver:hover{border-color:var(--suave)}
 .cabecera-alumno{display:flex;align-items:center;gap:14px;margin-bottom:20px;flex-wrap:wrap}
 .evolucion{display:flex;align-items:stretch;gap:6px;height:150px;padding-top:6px}
 .col{flex:1;max-width:52px;display:flex;flex-direction:column;align-items:center;gap:5px}
 /* El hueco es quien tiene altura real: sin el, el porcentaje del tallo se
    resuelve contra una caja sin altura y las barras salen de 4 px. */
 .col .hueco{flex:1;width:100%%;display:flex;align-items:flex-end}
 .col .tallo{width:100%%;border-radius:3px 3px 0 0;min-height:4px}
 .col small{color:var(--suave);font-size:10.5px;white-space:nowrap}
 .col b{font-size:12px;font-variant-numeric:tabular-nums}
 .selector{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:16px}
 .selector button{background:var(--fondo);border:1px solid var(--linea);border-radius:20px;
                  color:var(--texto);font:inherit;font-size:13px;padding:6px 14px;cursor:pointer}
 .selector button[aria-pressed=true]{background:var(--acento);border-color:var(--acento);color:#fff}
 .comparador{display:grid;grid-template-columns:1fr 1fr;gap:16px}
 @media (max-width:700px){.comparador{grid-template-columns:1fr}}
 .figura{background:var(--lienzo);border:1px solid var(--linea);border-radius:10px;padding:12px}
 .figura header{display:flex;justify-content:space-between;align-items:baseline;
                margin-bottom:8px;gap:10px}
 .figura .cuando{font-size:12px;color:var(--suave)}
 .figura svg{display:block;margin:0 auto;width:100%%;height:auto;max-width:%(ancho)dpx}
 .mandos{display:flex;align-items:center;gap:12px;margin-top:14px}
 .mandos input{flex:1;accent-color:var(--acento)}
 .sesion{display:grid;grid-template-columns:74px 1fr 54px;gap:12px;align-items:start;
         padding:11px 0;border-top:1px solid var(--linea)}
 .sesion:first-child{border-top:none}
 .sesion .cuando{color:var(--suave);font-size:13px;font-variant-numeric:tabular-nums}
 .sesion .que{font-size:14px}
 .sesion .fallos{color:var(--suave);font-size:12.5px;margin-top:3px}
</style></head><body><div class="envoltorio">

<!-- ============ VISTA CLASE ============ -->
<div id="vista-clase">
  <h1>Panel del gimnasio</h1>
  <p class="sub">%(n_sesiones)d sesiones evaluadas &middot; toca un alumno para ver su evolucion</p>

  <div class="tarjetas">
    <div class="tarjeta"><div class="valor">%(n_alumnos)d</div><div class="etiqueta">Alumnos</div></div>
    <div class="tarjeta"><div class="valor">%(n_sesiones)d</div><div class="etiqueta">Sesiones</div></div>
    <div class="tarjeta"><div class="valor">%(media).1f</div><div class="etiqueta">Media de clase</div></div>
    <div class="tarjeta"><div class="valor">%(n_corregidas)d</div><div class="etiqueta">Notas corregidas</div></div>
  </div>

  <section>
    <h2>Alumnos</h2>
    <div class="scroll"><table>
      <tr><th>Alumno</th><th>Ultima</th><th>Media</th><th>Tendencia</th>
          <th>Sesiones</th><th>Corregidas</th><th>Evolucion</th></tr>
      %(filas)s
    </table></div>
  </section>

  <section><h2>Lo que mas falla en la clase</h2><ul>%(errores)s</ul></section>

  <section>
    <h2>Ajuste al criterio del sabum-nim</h2>
    <p style="margin:0;font-size:14px">%(calibracion)s</p>
    %(aviso)s
  </section>
</div>

<!-- ============ VISTA ALUMNO ============ -->
<div id="vista-alumno" class="oculto">
  <div class="cabecera-alumno">
    <button class="volver" id="volver">&larr; Todos los alumnos</button>
    <h1 id="nombre-alumno" style="margin:0"></h1>
  </div>

  <section>
    <h2>Evolucion de la nota</h2>
    <div class="evolucion" id="evolucion"></div>
  </section>

  <section id="seccion-mejoria">
    <h2>La misma tecnica, antes y ahora</h2>
    <div class="selector" id="selector-tecnica"></div>
    <div class="comparador" id="comparador"></div>
    <div class="mandos">
      <button class="volver" id="play">Pausa</button>
      <input id="tiempo" type="range" min="0" value="0" aria-label="Fotograma">
    </div>
    <p class="sub" style="margin:12px 0 0">La figura no es el cuerpo del alumno:
    solo se ha guardado como se mueve, no como es.</p>
  </section>

  <section>
    <h2>Sesiones</h2>
    <div id="sesiones"></div>
  </section>
</div>

<footer>IA_TKD &middot; el sistema propone, el sabum-nim decide</footer>
</div>

<script>
const DATOS = %(datos)s;
%(js_dibujo)s

const $ = (s) => document.querySelector(s);
let reproduccion = null;

function color(n) { return n >= 7.5 ? "var(--bien)" : (n >= 5 ? "var(--medio)" : "var(--flojo)"); }
function clase(n) { return n >= 7.5 ? "bien" : (n >= 5 ? "medio" : "flojo"); }

function pintarEvolucion(sesiones) {
  $("#evolucion").innerHTML = sesiones.map(s => `
    <div class="col" title="${s.tecnica}">
      <b>${s.nota.toFixed(1)}</b>
      <div class="hueco">
        <div class="tallo" style="height:${Math.max(6, s.nota * 10)}%%;background:${color(s.nota)}"></div>
      </div>
      <small>${s.fecha.slice(0, 5)}</small>
    </div>`).join("");
}

function pintarSesiones(sesiones) {
  $("#sesiones").innerHTML = [...sesiones].reverse().map(s => `
    <div class="sesion">
      <span class="cuando">${s.fecha}</span>
      <div>
        <div class="que">${s.tecnica}${s.corregida ? " &middot; <i>nota del maestro</i>" : ""}</div>
        ${s.errores.length ? `<div class="fallos">${s.errores.join(" &middot; ")}</div>` : ""}
      </div>
      <span class="nota ${clase(s.nota)}">${s.nota.toFixed(1)}</span>
    </div>`).join("");
}

function pintarComparacion(comp) {
  const caja = $("#comparador");
  caja.innerHTML = ["primera", "ultima"].map(k => `
    <div class="figura">
      <header>
        <strong>${k === "primera" ? "Primera vez" : "Ultima vez"}</strong>
        <span class="cuando">${comp[k].fecha}</span>
      </header>
      <svg id="fig-${k}" viewBox="0 0 %(ancho)d %(alto)d"></svg>
      <header style="margin:8px 0 0">
        <span class="cuando">Nota</span>
        <span class="nota ${clase(comp[k].nota)}">${comp[k].nota.toFixed(1)}</span>
      </header>
    </div>`).join("");

  const barra = $("#tiempo"), boton = $("#play");
  reproduccion = reproductor(
    [{ svg: $("#fig-primera"), datos: comp.primera.dibujo },
     { svg: $("#fig-ultima"), datos: comp.ultima.dibujo }],
    (i, total) => { barra.max = total - 1; barra.value = i; });

  boton.textContent = "Pausa";
  boton.onclick = () => { boton.textContent = reproduccion.alternar() ? "Pausa" : "Reproducir"; };
  barra.oninput = () => { reproduccion.ir(+barra.value); boton.textContent = "Reproducir"; };
}

function abrirAlumno(nombre) {
  const d = DATOS[nombre];
  if (!d) return;
  $("#nombre-alumno").textContent = nombre;
  pintarEvolucion(d.sesiones);
  pintarSesiones(d.sesiones);

  const tecnicas = Object.keys(d.comparaciones);
  const seccion = $("#seccion-mejoria");
  if (!tecnicas.length) {
    seccion.classList.add("oculto");
  } else {
    seccion.classList.remove("oculto");
    $("#selector-tecnica").innerHTML = tecnicas.map((t, i) =>
      `<button data-tec="${t}" aria-pressed="${i === 0}">${t}</button>`).join("");
    $("#selector-tecnica").querySelectorAll("button").forEach(b => {
      b.onclick = () => {
        $("#selector-tecnica").querySelectorAll("button")
          .forEach(o => o.setAttribute("aria-pressed", o === b));
        pintarComparacion(d.comparaciones[b.dataset.tec]);
      };
    });
    pintarComparacion(d.comparaciones[tecnicas[0]]);
  }

  $("#vista-clase").classList.add("oculto");
  $("#vista-alumno").classList.remove("oculto");
  window.scrollTo(0, 0);
}

document.querySelectorAll("tr[data-alumno]").forEach(fila => {
  const abrir = () => abrirAlumno(fila.dataset.alumno);
  fila.addEventListener("click", abrir);
  fila.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); abrir(); }
  });
});

$("#volver").onclick = () => {
  $("#vista-alumno").classList.add("oculto");
  $("#vista-clase").classList.remove("oculto");
  window.scrollTo(0, 0);
};
</script>
</body></html>"""


# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Genera el panel del gimnasio.")
    ap.add_argument("--salida", default=SALIDA)
    ap.add_argument("--sesiones", default=session.SESIONES_DIR,
                    help="Carpeta de sesiones a resumir")
    ap.add_argument("--abrir", action="store_true", help="Abrirlo en el navegador")
    args = ap.parse_args()

    registros = session.listar(args.sesiones)
    por_alumno, validas, antiguas = agrupar(registros)
    desviacion = session.desviacion_del_sistema(args.sesiones)
    datos = construir_datos(por_alumno, args.sesiones)

    os.makedirs(os.path.dirname(args.salida) or ".", exist_ok=True)
    with open(args.salida, "w", encoding="utf-8") as f:
        f.write(construir_html(por_alumno, validas, antiguas, desviacion, datos))

    comparables = sum(len(d["comparaciones"]) for d in datos.values())
    print("Panel generado: %s" % args.salida)
    print("  %d alumnos, %d sesiones evaluadas" % (len(por_alumno), len(validas)))
    print("  %d tecnicas con antes y despues para comparar" % comparables)
    if antiguas:
        print("  %d sesiones de formato antiguo excluidas" % antiguas)

    if args.abrir:
        webbrowser.open("file://" + os.path.abspath(args.salida))
    return 0


if __name__ == "__main__":
    sys.exit(main())
