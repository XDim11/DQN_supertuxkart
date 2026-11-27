"""Diagnóstico de "DLL load failed while importing pystk2" en Windows.

Busca el módulo compilado de pystk2, lee qué DLL necesita (y lo que necesitan
esas DLL) e intenta cargarlas una a una para decir cuál falta.

    pip install pefile
    python tools/windows/diagnostico_pystk2.py
"""

import ctypes
import glob
import importlib.util
import os
import sys

PISTAS = {
    "msvcp140": "Instala Microsoft Visual C++ Redistributable x64 (vc_redist.x64.exe).",
    "vcruntime140": "Instala Microsoft Visual C++ Redistributable x64 (vc_redist.x64.exe).",
    "concrt140": "Instala Microsoft Visual C++ Redistributable x64 (vc_redist.x64.exe).",
    "api-ms-win-crt": "Instala Microsoft Visual C++ Redistributable x64 y las actualizaciones de Windows.",
    "opengl32": "Actualiza el controlador de la tarjeta gráfica.",
    "mf": "Windows edición N/KN: instala el 'Media Feature Pack' desde Configuración > Aplicaciones > Características opcionales.",
    "msvfw32": "Windows edición N/KN: instala el 'Media Feature Pack'.",
    "python3": "La versión de Python no coincide con la del paquete: reinstala PySuperTuxKart2 en este entorno.",
}


def buscar_pyd():
    spec = importlib.util.find_spec("pystk2")
    if spec is None or spec.origin is None:
        return None
    if spec.origin.lower().endswith(".pyd"):
        return spec.origin
    candidatos = glob.glob(os.path.join(os.path.dirname(spec.origin), "pystk2*.pyd"))
    return candidatos[0] if candidatos else spec.origin


def carpetas_de_busqueda(carpeta_pyd):
    sysroot = os.environ.get("SystemRoot", r"C:\Windows")
    return [
        carpeta_pyd,
        os.path.dirname(sys.executable),
        sys.prefix,
        os.path.join(sys.prefix, "Library", "bin"),
        os.path.join(sysroot, "System32"),
    ]


def localizar(nombre, carpetas):
    for carpeta in carpetas:
        ruta = os.path.join(carpeta, nombre)
        if os.path.isfile(ruta):
            return ruta
    return None


def importaciones(ruta, pefile):
    pe = pefile.PE(ruta, fast_load=True)
    pe.parse_data_directories(
        directories=[
            pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_IMPORT"],
            pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT"],
        ]
    )
    nombres = [e.dll.decode() for e in getattr(pe, "DIRECTORY_ENTRY_IMPORT", [])]
    nombres += [e.dll.decode() for e in getattr(pe, "DIRECTORY_ENTRY_DELAY_IMPORT", [])]
    pe.close()
    return sorted(set(nombres), key=str.lower)


def se_puede_cargar(nombre, ruta):
    try:
        ctypes.WinDLL(ruta or nombre)
        return True, ""
    except OSError as e:
        return False, str(e)


def revisar(ruta, carpetas, pefile, vistos, nivel=0):
    faltan = []
    for nombre in importaciones(ruta, pefile):
        clave = nombre.lower()
        if clave in vistos:
            continue
        vistos.add(clave)
        ubicacion = localizar(nombre, carpetas)
        ok, error = se_puede_cargar(nombre, ubicacion)
        sangria = "  " * (nivel + 1)
        if ok:
            continue
        if ubicacion is None and not clave.startswith("api-ms-win"):
            print(f"{sangria}FALTA      {nombre}  (no está en ninguna carpeta)")
            faltan.append(nombre)
        else:
            print(f"{sangria}NO CARGA   {nombre}  ({ubicacion or 'sistema'}): {error}")
            faltan.append(nombre)
            if ubicacion:
                faltan += revisar(ubicacion, carpetas, pefile, vistos, nivel + 1)
    return faltan


def main():
    print("Python:", sys.version)
    print("Ejecutable:", sys.executable)
    if sys.platform != "win32":
        print("Este diagnóstico es solo para Windows.")
        return

    pyd = buscar_pyd()
    if pyd is None:
        print("pystk2 no está instalado en este entorno: pip install PySuperTuxKart2")
        return
    print("Módulo:", pyd)

    try:
        import pefile
    except ImportError:
        print("Falta pefile. Ejecuta: pip install pefile")
        return

    carpeta = os.path.dirname(pyd)
    for c in carpetas_de_busqueda(carpeta):
        if os.path.isdir(c):
            try:
                os.add_dll_directory(c)
            except OSError:
                pass

    print("\nRevisando dependencias de pystk2...")
    faltan = revisar(pyd, carpetas_de_busqueda(carpeta), pefile, set())

    if not faltan:
        print("\nTodas las DLL se cargan. Prueba otra vez: python -c \"import pystk2\"")
        return

    print("\nQué hacer:")
    sugerencias = []
    for nombre in faltan:
        for clave, texto in PISTAS.items():
            if nombre.lower().startswith(clave) and texto not in sugerencias:
                sugerencias.append(texto)
    lib_stk = {"libastcenc", "libcurl", "libfreetype", "libharfbuzz", "libjpeg-62",
               "libmbedcrypto", "libshaderc_shared", "libzlib", "sdl2"}
    if any(n.lower().removesuffix(".dll") in lib_stk for n in faltan):
        sugerencias.insert(0, "Faltan librerías de SuperTuxKart: ejecuta "
                              "python tools/windows/arreglar_dlls_pystk2.py")
    for texto in sugerencias or ["Revisa la lista de DLL que faltan."]:
        print(" -", texto)


if __name__ == "__main__":
    main()
