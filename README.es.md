# DQN SuperTuxKart

[English](README.md) | **Español**

Agente Deep Q-Network (DQN) en PyTorch que aprende a correr en [SuperTuxKart](https://supertuxkart.net) con [pystk2-gymnasium](https://github.com/bpiwowar/pystk2-gymnasium).

El proyecto sigue la estructura de la serie de vídeos *DQN PyTorch Beginners Tutorial: Flappy Bird*: memoria de experiencias, red objetivo, épsilon-greedy y optimización por lotes. Adapta cada paso a un juego mucho más difícil, con carrera continua, muchas entradas, rivales y varias pistas.

## Características

- **DQN clásica** en PyTorch puro: memoria de experiencias, red objetivo, exploración épsilon-greedy y recorte de gradiente.
- **Estado y acciones compactos**: las observaciones de SuperTuxKart se convierten en un solo vector (symlog + one-hot), y las 1.120 combinaciones de mandos se reducen a 10 acciones con sentido.
- **Recompensa mejorada**: premia conducir bien (avanzar, adelantar) y castiga salirse de la pista, ir en dirección contraria y quedarse atascado.
- **Entrenamiento en varias pistas**, desde una lista (al azar o por orden) o con todas las del juego.
- **Entrenamiento reanudable**: un checkpoint completo en cada episodio (pesos, optimizador, épsilon e historial) y copias de seguridad automáticas antes de cada entrenamiento.
- **Formato oficial de agente**: el agente entrenado de `stk_actor/` compite con el comando del propio juego, `pystk2 race`, contra bots u otros agentes.
- **Listo para VS Code**: configuraciones de ejecución y depuración para cada paso.

## Cómo funciona

| | Flappy Bird (tutorial) | SuperTuxKart (este proyecto) |
|---|---|---|
| Entorno | `FlappyBird-v0` | `supertuxkart/flattened_multidiscrete-v0` |
| Estado | 12 números | Distancias, velocidad, ángulos hacia la pista, objetos y karts cercanos, power-ups… aplanados en un vector |
| Acciones | 2 (aletear / no aletear) | 10: recto, giros suaves y fuertes, frenar, derrape a cada lado, nitro, disparar |
| Fin del episodio | El pájaro muere | Fin de carrera, 1.500 pasos (150 s) o 10 s atascado |
| Optimización | Una vez por episodio | Cada 4 pasos (una carrera tiene hasta 1.500) |

### Recompensa (perfiles `supertuxkart2` y `supertuxkart3`)

La recompensa original del entorno da hasta +2 *por paso* según la posición en carrera, unas 10 veces más que por avanzar. La posición depende sobre todo de la salida, que es aleatoria. El wrapper `RecompensaMejorada` la sustituye al entrenar:

| Situación | Recompensa |
|---|---|
| Avance por la pista | + metros / 10 en cada paso |
| Adelantar / ser adelantado | +1 / −1 |
| Tiempo | −0,01 por paso |
| Fuera de pista | −0,2 por paso |
| Dirección contraria (retroceder 3 pasos seguidos) | −0,5 por paso |
| Atasco (sin avanzar 10 s, se corta el episodio) | −1 |
| Meta | +10, más hasta +10 según la posición final |

Todos los valores se configuran en `hyperparameters.yml`. Las carreras con `pystk2 race` no cambian: la recompensa solo se usa para entrenar.

### Relación con el tutorial

| Paso del tutorial | Archivo |
|---|---|
| Vídeos 1-3: entorno, red, memoria de experiencias, hiperparámetros | `prueba_entorno.py`, `stk_actor/dqn.py`, `experience_replay.py`, `hyperparameters.yml` |
| Vídeos 4-5: épsilon-greedy, red objetivo, depuración | `agent.py`, `.vscode/launch.json` |
| Vídeos 6-7: optimización por lotes | `agent.py` → `optimize()` |
| Vídeo 8: logs, mejor modelo, gráficos, `--train` | `agent.py`, `runs/` |
| Elegir un estado sencillo (Flappy Bird sin LIDAR) | `stk_actor/wrappers.py` → `KartDQNWrapper` |

## Estructura del proyecto

```
├── agent.py                 # Agente DQN: entrenamiento, prueba, checkpoints, gráficos
├── experience_replay.py     # Memoria de experiencias (deque)
├── hyperparameters.yml      # Perfiles: cartpole1, supertuxkart1/2/3
├── prueba_entorno.py        # Prueba del entorno con acciones aleatorias
├── listar_pistas.py         # Muestra los nombres de las pistas
├── carrera.py               # Lanza `pystk2 race stk_actor` (cómodo desde VS Code)
├── diagnostico_pystk2.py    # Windows: busca las DLL que le faltan a pystk2
├── requirements.txt
├── .vscode/launch.json      # Configuraciones de ejecución y depuración
└── stk_actor/               # Agente autónomo para `pystk2 race`
    ├── pystk_actor.py       # env_name, get_wrappers(), get_actor()
    ├── dqn.py               # Red de política
    ├── wrappers.py          # Adaptador de estado/acciones, recompensa, atascos, pistas
    └── pystk_actor.pth      # Pesos entrenados (los crea el entrenamiento)
```

## Instalación

Necesita Python 3.10–3.14 (64 bits).

```bash
conda create -n dqn python=3.11
conda activate dqn
```

1. Instala primero PyTorch, eligiendo tu sistema y CUDA o CPU en <https://pytorch.org/get-started/locally>.
2. Instala el resto:
   ```bash
   pip install -r requirements.txt
   ```

La primera vez que arranca SuperTuxKart, descarga los recursos del juego.

## Inicio rápido

```bash
python prueba_entorno.py                  # 1. el kart conduce al azar en una ventana
python -m stk_actor.dqn                   # 2. comprobación de la red
python agent.py cartpole1 --train         # 3. validar el algoritmo en CartPole
python agent.py supertuxkart2 --train     # 4. entrenar en una pista
python agent.py supertuxkart2             # 5. ver al agente conducir (sin exploración)
pystk2 race stk_actor --track lighthouse  # 6. carrera contra bots
```

El entrenamiento va sin gráficos. Añade `--render` para verlo y páralo con `Ctrl+C`. En `runs/` se guardan los logs, el mejor modelo y un gráfico de recompensa y épsilon.

## Perfiles de entrenamiento

| Perfil | Descripción |
|---|---|
| `cartpole1` | CartPole, para depurar el algoritmo |
| `supertuxkart1` | SuperTuxKart con la recompensa original del entorno, una pista |
| `supertuxkart2` | Recompensa mejorada, una pista |
| `supertuxkart3` | Recompensa mejorada, varias pistas; mejor modelo según la media de 20 episodios |

## Continuar un entrenamiento

```bash
python agent.py supertuxkart2 --train --continuar                     # desde runs/<perfil>_checkpoint.pt
python agent.py supertuxkart3 --train --continuar runs/supertuxkart2_checkpoint.pt
python agent.py supertuxkart2 --train --continuar --epsilon 0.02 --epsilon-min 0.02
python agent.py supertuxkart2 --modelo runs/copias/<carpeta>/supertuxkart2.pt   # probar un modelo guardado
```

- El checkpoint se actualiza al final de cada episodio. La memoria de experiencias no se guarda.
- Antes de cada entrenamiento, los modelos existentes se copian a `runs/copias/<perfil>_<fecha>/`.

## Entrenar en varias pistas

En el perfil `supertuxkart3`:

```yaml
pistas: [lighthouse, zengarden, hacienda]   # o null = todas las pistas del juego
modo_pistas: aleatorio                      # o "rotar" (por orden)
```

Ejecuta `python listar_pistas.py` para ver los nombres válidos. Cada línea del entrenamiento muestra la pista del episodio. Para comprobar si generaliza, haz carreras en una pista que no esté en la lista.

## Carreras y evaluación

```bash
pystk2 race stk_actor --track lighthouse --num-karts 3
pystk2 race stk_actor ruta/a/pystk2-gymnasium/examples/heuristic_agent --output resultados.json
```

Opciones útiles: `--laps 2`, `--hide` (sin gráficos) y `--record carrera.mp4` (requiere `pip install "pystk2-gymnasium[record]"`). Para compartir el agente, comprime la carpeta `stk_actor` y ejecuta `pystk2 race stk_actor.zip`.

## Solución de problemas (Windows)

| Error | Solución |
|---|---|
| `DLL load failed while importing pystk2` | El paquete de Windows de PySuperTuxKart2 0.7.4 no incluye algunas de sus librerías (SDL2, zlib, curl…). Ejecuta `python diagnostico_pystk2.py` para ver cuáles faltan y cópialas junto a `pystk2*.pyd` en `site-packages`. Salen de las [dependencias de SuperTuxKart 1.5 para Windows](https://github.com/supertuxkart/dependencies/releases/tag/1.5). |
| `OMP: Error #15 … libiomp5md.dll already initialized` | Hay dos copias de OpenMP (Anaconda + PyTorch). Renombra `envs\dqn\Library\bin\libiomp5md.dll` o define `KMP_DUPLICATE_LIB_OK=TRUE` (el propio mensaje de Intel avisa de que puede provocar cierres o resultados incorrectos). |
| `conda` no se reconoce en la terminal de VS Code | Ejecuta `conda init powershell` desde Anaconda Prompt y reinicia VS Code, o llama directamente a `envs\dqn\python.exe`. |

## Siguientes pasos

- Double DQN y Dueling DQN (vídeos posteriores del tutorial)
- Memoria de experiencias con prioridad (prioritized experience replay)
- Red más grande o varios fotogramas seguidos, para anticipar mejor las curvas

## Créditos

- Estructura base: serie de vídeos *DQN PyTorch Beginners Tutorial: Flappy Bird*.
- Entorno: [pystk2-gymnasium](https://github.com/bpiwowar/pystk2-gymnasium) y [PySuperTuxKart2](https://github.com/bpiwowar/pystk2).
- Juego: [SuperTuxKart](https://supertuxkart.net).
