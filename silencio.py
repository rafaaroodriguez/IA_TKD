"""
silencio.py
Calla el ruido de arranque de MediaPipe.

Hay que importarlo ANTES que mediapipe: parte del trabajo son variables de
entorno que solo se leen al cargar la libreria.

Los mensajes vienen de dos sitios distintos y necesitan soluciones distintas:

  - El aviso de protobuf ("SymbolDatabase.GetPrototype() is deprecated") es un
    warning de Python normal y se filtra con el modulo warnings.

  - Los "W0000 ... inference_feedback_manager.cc" y el "All log messages before
    absl::InitializeLog()" los escribe la capa C++ de TensorFlow Lite
    directamente sobre el descriptor 2, antes de que absl este inicializado.
    Ni warnings ni logging los ven. La unica forma de callarlos es redirigir el
    descriptor a nivel de sistema operativo mientras corre la inferencia.

Para depurar, con IA_TKD_VERBOSO=1 no se silencia nada.

    $env:IA_TKD_VERBOSO = "1"     # PowerShell
"""

import contextlib
import os
import sys
import warnings

VERBOSO = os.environ.get("IA_TKD_VERBOSO", "").strip() not in ("", "0", "false")

if not VERBOSO:
    # Tienen que estar puestas antes de importar mediapipe
    os.environ.setdefault("GLOG_minloglevel", "3")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    os.environ.setdefault("GLOG_logtostderr", "0")
    os.environ.setdefault("ABSL_MIN_LOG_LEVEL", "3")

    warnings.filterwarnings("ignore", category=UserWarning,
                            module=r"google\.protobuf.*")
    warnings.filterwarnings("ignore", message=r".*SymbolDatabase\.GetPrototype.*")


@contextlib.contextmanager
def sin_ruido_nativo():
    """
    Silencia el stderr nativo dentro del bloque.

    Solo se usa alrededor de las llamadas a MediaPipe, no de todo el programa:
    fuera de aqui el stderr sigue vivo, y si salta una excepcion se restaura
    antes de que se imprima la traza, asi que los errores de verdad se siguen
    viendo enteros.
    """
    if VERBOSO:
        yield
        return

    try:
        fd = sys.stderr.fileno()
    except (AttributeError, ValueError, OSError):
        yield  # stderr redirigido a algo sin descriptor real
        return

    sys.stderr.flush()
    copia = os.dup(fd)
    nulo = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(nulo, fd)
        yield
    finally:
        sys.stderr.flush()
        os.dup2(copia, fd)
        os.close(copia)
        os.close(nulo)
