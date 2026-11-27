"""Arreglo de "DLL load failed while importing pystk2" en Windows.

El paquete PySuperTuxKart2 0.7.4 para Windows no incluye las librerías con las
que se compiló (SDL2, zlib, curl, FreeType...). Este script:

1. descarga el paquete oficial de dependencias de SuperTuxKart 1.5 para Windows
   (https://github.com/supertuxkart/dependencies/releases/tag/1.5);
2. copia las DLL necesarias junto al módulo pystk2 de tu entorno;
3. comprueba que `import pystk2` ya funciona.

Uso (con el entorno del proyecto):
    python tools/windows/arreglar_dlls_pystk2.py
    python tools/windows/arreglar_dlls_pystk2.py --zip dependencies-win-x86_64.zip   # sin descargar

Para ver qué DLL faltan sin cambiar nada: python tools/windows/diagnostico_pystk2.py
"""

import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile

URL_DEPENDENCIAS = (
    "https://github.com/supertuxkart/dependencies/releases/download/1.5/"
    "dependencies-win-x86_64.zip"
)

# DLL que importa pystk2 directamente, y las que estas necesitan a su vez
DLLS = [
    "libastcenc.dll",
    "libcurl.dll",
    "libfreetype.dll",
    "libharfbuzz.dll",
    "libjpeg-62.dll",
    "libmbedcrypto.dll",
    "libmbedtls.dll",
    "libmbedx509.dll",
    "libpng16.dll",
    "libshaderc_shared.dll",
    "libzlib.dll",
    "SDL2.dll",
]


def descargar(url, destino):
    print(f"Descargando {url} ...")
    with urllib.request.urlopen(url) as respuesta, open(destino, "wb") as salida:
        shutil.copyfileobj(respuesta, salida)
    print(f"Descargado ({os.path.getsize(destino) / 1e6:.1f} MB)")


def extraer_dlls(ruta_zip, carpeta_destino):
    """Extrae solo las DLL de la lista (de la carpeta bin/ del paquete)."""
    os.makedirs(carpeta_destino, exist_ok=True)
    encontradas = []
    with zipfile.ZipFile(ruta_zip) as z:
        por_nombre = {
            os.path.basename(n).lower(): n for n in z.namelist() if "/bin/" in n
        }
        for dll in DLLS:
            interno = por_nombre.get(dll.lower())
            if interno is None:
                continue
            with z.open(interno) as origen, open(
                os.path.join(carpeta_destino, dll), "wb"
            ) as salida:
                shutil.copyfileobj(origen, salida)
            encontradas.append(dll)
    faltan = sorted(set(DLLS) - set(encontradas))
    if faltan:
        raise RuntimeError(f"El paquete no contiene: {faltan}")
    return encontradas


def carpeta_de_pystk2():
    spec = importlib.util.find_spec("pystk2")  # no carga el módulo
    if spec is None or spec.origin is None:
        return None
    return os.path.dirname(spec.origin)


def probar_import():
    r = subprocess.run(
        [sys.executable, "-c", "import pystk2; print('pystk2 se importa bien')"],
        capture_output=True,
        text=True,
    )
    return r.returncode == 0, (r.stdout + r.stderr).strip()


def copiar(origen, destino):
    for dll in DLLS:
        shutil.copy2(os.path.join(origen, dll), destino)
    print(f"Copiadas {len(DLLS)} DLL en {destino}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--zip", help="Usar un dependencies-win-x86_64.zip ya descargado")
    args = parser.parse_args()

    if sys.platform != "win32":
        print("Este arreglo es solo para Windows (en Linux y macOS no hace falta).")
        return 1

    print("Python:", sys.executable)
    carpeta = carpeta_de_pystk2()
    if carpeta is None:
        print("pystk2 no está instalado en este entorno: pip install -r requirements.txt")
        return 1

    ok, _ = probar_import()
    if ok:
        print("pystk2 ya funciona; no hace falta hacer nada.")
        return 0

    with tempfile.TemporaryDirectory() as tmp:
        ruta_zip = args.zip
        if ruta_zip is None:
            ruta_zip = os.path.join(tmp, "dependencies-win-x86_64.zip")
            descargar(URL_DEPENDENCIAS, ruta_zip)
        carpeta_dlls = os.path.join(tmp, "dlls")
        extraer_dlls(ruta_zip, carpeta_dlls)

        # 1) Junto al módulo pystk2 (site-packages)
        copiar(carpeta_dlls, carpeta)
        ok, salida = probar_import()

        # 2) Si no basta, también en Library\bin (carpeta de DLL de conda)
        if not ok:
            library_bin = os.path.join(sys.prefix, "Library", "bin")
            os.makedirs(library_bin, exist_ok=True)
            copiar(carpeta_dlls, library_bin)
            ok, salida = probar_import()

    print(salida)
    if ok:
        print("\nListo. Siguiente paso: python prueba_entorno.py")
        return 0
    print("\nSigue fallando. Ejecuta tools/windows/diagnostico_pystk2.py y revisa la salida.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
