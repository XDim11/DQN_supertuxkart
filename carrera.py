"""Lanza una carrera con el comando del propio juego (`pystk2 race`).

Es lo mismo que escribir en la terminal:

    pystk2 race stk_actor --num-karts 3 --track lighthouse

pero se puede ejecutar y depurar desde VS Code. Cualquier argumento extra se pasa
tal cual a `pystk2 race`, por ejemplo, para correr contra el agente heurístico
del repositorio:

    python carrera.py ../pystk2-gymnasium-main/examples/heuristic_agent
    python carrera.py --record carrera.mp4      # requiere pystk2-gymnasium[record]
"""

import sys

from pystk2_gymnasium.cli import main

if __name__ == "__main__":
    extra = sys.argv[1:]
    opciones = []
    if "--track" not in extra:
        opciones += ["--track", "lighthouse"]
    if "--num-karts" not in extra:
        opciones += ["--num-karts", "3"]
    sys.argv = ["pystk2", "race", "stk_actor", *extra, *opciones]
    main()
