"""
catalog.py
Descubre automaticamente las tecnicas y tuls disponibles recorriendo Videos/.

Antes habia que pasar por linea de comandos la ruta del .npy de referencia. Con
esto el alumno solo elige de una lista, y anadir una tecnica nueva es dejar su
video en una carpeta y ejecutar rebuild_references.py: no se toca codigo.

Estructura esperada (la profundidad puede variar):
    Videos/tecnica/Makgi/<nombre>/<nombre>.mp4  + reference_pose.npz
    Videos/tul/<nombre>/<nombre>.mp4            + reference_pose.npz
"""

import os

from pose_utils import PoseSequence

VIDEOS_DIR = "Videos"
REFERENCE_NAME = "reference_pose.npz"
_VIDEO_EXT = (".mp4", ".mov", ".avi", ".mkv")


class Tecnica:
    """Una tecnica o tul del catalogo."""

    def __init__(self, nombre, tipo, familia, carpeta, video, referencia):
        self.nombre = nombre
        self.tipo = tipo          # "tecnica" o "tul"
        self.familia = familia    # "Makgi", etc. Puede ser None
        self.carpeta = carpeta
        self.video = video
        self.referencia = referencia
        self._calidad = None

    @property
    def lista_para_evaluar(self):
        return self.referencia is not None

    @property
    def calidad(self):
        """
        Fiabilidad del patron, de 0 a 1: en que fraccion de los fotogramas se
        detecto a la persona.

        Importa mas de lo que parece. Un patron sacado de un video tutorial
        (con caratula, explicaciones y repeticiones a los dos lados) da medidas
        sin sentido -- una apertura de postura de 2 cm -- y el alumno recibe
        una nota incoherente sin saber por que. Mejor avisar antes de evaluar.
        """
        if self._calidad is None:
            try:
                self._calidad = self.cargar_referencia().detection_rate
            except (OSError, ValueError, FileNotFoundError):
                self._calidad = 0.0
        return self._calidad

    @property
    def fiable(self):
        return self.calidad >= 0.9

    @property
    def etiqueta(self):
        if self.familia:
            return "%s / %s / %s" % (self.tipo, self.familia, self.nombre)
        return "%s / %s" % (self.tipo, self.nombre)

    @property
    def referencias_extra(self):
        """
        Ejecuciones adicionales en `<carpeta>/refs/`.

        Cuantas mas haya, mejor: con una sola referencia el sistema no puede
        distinguir "otro practicante haciendolo bien" de "otra tecnica", porque
        hay que inventarse cuanto puede variar una ejecucion correcta. Con
        varias, esa variacion se mide.
        """
        carpeta = os.path.join(self.carpeta, "refs")
        if not os.path.isdir(carpeta):
            return []
        return sorted(os.path.join(carpeta, f) for f in os.listdir(carpeta)
                      if f.lower().endswith(".npz"))

    def cargar_referencias(self):
        """Todas las ejecuciones de referencia disponibles."""
        return [self.cargar_referencia()] + [PoseSequence.load(p)
                                             for p in self.referencias_extra]

    @property
    def n_referencias(self):
        return (1 if self.lista_para_evaluar else 0) + len(self.referencias_extra)

    def cargar_referencia(self):
        if not self.lista_para_evaluar:
            raise FileNotFoundError(
                "%s no tiene patron generado. Ejecuta: "
                "python rebuild_references.py" % self.nombre)
        return PoseSequence.load(self.referencia)

    def __repr__(self):
        return "<Tecnica %s>" % self.etiqueta


def cargar_catalogo(root=VIDEOS_DIR):
    """Devuelve la lista de tecnicas encontradas, ordenada por etiqueta."""
    tecnicas = []

    for dirpath, _dirnames, filenames in os.walk(root):
        videos = [f for f in filenames if f.lower().endswith(_VIDEO_EXT)]
        if not videos:
            continue

        rel = os.path.relpath(dirpath, root)
        partes = [p for p in rel.split(os.sep) if p not in (".", "")]
        if not partes:
            continue

        nombre = partes[-1]
        tipo = partes[0] if len(partes) > 1 else "tecnica"
        familia = partes[1] if len(partes) > 2 else None

        referencia = os.path.join(dirpath, REFERENCE_NAME)
        tecnicas.append(Tecnica(
            nombre=nombre, tipo=tipo, familia=familia, carpeta=dirpath,
            video=os.path.join(dirpath, sorted(videos)[0]),
            referencia=referencia if os.path.exists(referencia) else None,
        ))

    return sorted(tecnicas, key=lambda t: t.etiqueta.lower())


def buscar(texto, root=VIDEOS_DIR):
    """Busca una tecnica por coincidencia parcial del nombre."""
    texto = texto.lower().strip()
    candidatas = [t for t in cargar_catalogo(root) if texto in t.nombre.lower()]
    if not candidatas:
        raise LookupError("No hay ninguna tecnica que contenga '%s'." % texto)
    if len(candidatas) > 1:
        exactas = [t for t in candidatas if t.nombre.lower() == texto]
        if len(exactas) == 1:
            return exactas[0]
    return candidatas[0]


if __name__ == "__main__":
    for t in cargar_catalogo():
        if not t.lista_para_evaluar:
            print("  [SIN PATRON] %s" % t.etiqueta)
            continue
        marca = "listo" if t.fiable else "REVISAR"
        extra = ("  %d ejecuciones" % t.n_referencias) if t.n_referencias > 1 else "  1 sola"
        print("  [%-8s] %-50s deteccion %3.0f%%%s"
              % (marca, t.etiqueta[:50], t.calidad * 100, extra))
