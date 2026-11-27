# DQN SuperTuxKart

[English](README.md) | **Español**

Agente Deep Q-Network (DQN) en PyTorch que aprende a correr en [SuperTuxKart](https://supertuxkart.net) con [pystk2-gymnasium](https://github.com/bpiwowar/pystk2-gymnasium).

El proyecto sigue la estructura de la serie de vídeos *DQN PyTorch Beginners Tutorial: Flappy Bird*: memoria de experiencias, red objetivo, épsilon-greedy y optimización por lotes. Adapta cada paso a un juego mucho más difícil, con carrera continua, muchas entradas, rivales y decenas de pistas.

![Curva de entrenamiento](docs/training_curve.png)

## Características

- **DQN en PyTorch puro**: memoria de experiencias, red objetivo, exploración épsilon-greedy y recorte de gradiente, y además, opcionalmente, **Double DQN**, **pérdida Huber**, **dos capas ocultas** y **Dueling DQN**.
- **Estado y acciones compactos**: las observaciones de SuperTuxKart se convierten en un vector de 160 valores (symlog + one-hot), y las 1.120 combinaciones de mandos se reducen a 10 acciones con sentido.
- **Recompensa mejorada**: premia conducir bien (avanzar, adelantar, coger nitro y cajas regalo) y castiga salirse de la pista, ir en dirección contraria, pisar plátanos y quedarse atascado.
- **Entrenamiento en varias pistas**, desde una lista (al azar o por orden) o con todas las del juego.
- **Entrenamiento reanudable**: un checkpoint completo en cada episodio (pesos, optimizador, épsilon e historial) y copias de seguridad automáticas antes de cada entrenamiento.
- **Formato oficial de agente**: el agente entrenado de `stk_actor/` compite con el comando del propio juego, `pystk2 race`, contra bots u otros agentes. Incluye un modelo ya entrenado.
- **Evaluación fija** (`evaluar.py`): las mismas carreras sin exploración (pistas y semillas) para cada modelo, para compararlos con datos reales.
- **Listo para VS Code**: configuraciones de ejecución y depuración para cada paso.

## Resultados

El agente incluido (`stk_actor/pystk_actor.pth`) se ha entrenado durante **9.563 episodios (6,7 millones de pasos)**: primero en una pista, luego en 6 y por último en todas las del juego.

| Fase | Episodios | Recompensa media por episodio |
|---|---|---|
| Inicio (acciones al azar) | primeros 20 | −44 |
| 1 pista (`supertuxkart2`) | 0–265 | 96 (últimos 50) |
| 6 pistas (`supertuxkart3`) | 266–8.619 | 112 |
| Todas las pistas (`supertuxkart3`, `pistas: null`) | 8.620–9.562 | 121 |

La recompensa es la mejorada que se describe más abajo, así que estas cifras no se pueden comparar con la recompensa original del entorno. En una carrera de ejemplo contra el agente heurístico del repositorio, en `stk_enterprise` (pista elegida al azar), el agente DQN quedó 2.º y el heurístico 3.º. Es una sola carrera, no una evaluación completa.

## Cómo funciona

| | Flappy Bird (tutorial) | SuperTuxKart (este proyecto) |
|---|---|---|
| Entorno | `FlappyBird-v0` | `supertuxkart/flattened_multidiscrete-v0` |
| Estado | 12 números | 160 valores: distancias, velocidad, ángulos hacia la pista, objetos y karts cercanos, power-ups… |
| Acciones | 2 (aletear / no aletear) | 10: recto, giros suaves y fuertes, frenar, derrape a cada lado, nitro, disparar |
| Red | 1 capa oculta | 1 capa oculta de 512 (`supertuxkart1`–`4`) o 2 de 256 con Double DQN + Huber (`supertuxkart5`) |
| Fin del episodio | El pájaro muere | Fin de carrera, 1.500 pasos (150 s) o 10 s atascado |
| Optimización | Una vez por episodio | Cada 4 pasos (una carrera tiene hasta 1.500) |

### Recompensa (perfiles `supertuxkart2`, `supertuxkart3` y `supertuxkart4`)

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
| *Solo `supertuxkart4`:* coger nitro / caja regalo | +0,3 (solo avanzando, como máximo 5 por episodio) |
| *Solo `supertuxkart4`:* pisar un plátano | −1 |

Todos los valores se configuran en `recompensa_params` de `hyperparameters.yml`. Los castigos (`castigo_*`) se escriben en positivo y el código los resta; los premios (`premio_*`) se suman. Un `castigo_*` negativo convertiría el castigo en premio. Las carreras con `pystk2 race` no cambian: la recompensa solo se usa para entrenar.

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
├── agent.py                  # Agente DQN: entrenamiento, prueba, checkpoints, gráficos
├── evaluar.py                # Carreras fijas sin exploración para comparar modelos
├── experience_replay.py      # Memoria de experiencias (deque)
├── hyperparameters.yml       # Perfiles: cartpole1, supertuxkart1/2/3/4/5
├── prueba_entorno.py         # Prueba del entorno con acciones aleatorias
├── listar_pistas.py          # Muestra los nombres de las pistas
├── carrera.py                # Lanza `pystk2 race stk_actor` (cómodo desde VS Code)
├── requirements.txt
├── .vscode/launch.json       # Configuraciones de ejecución y depuración
├── docs/training_curve.png
├── stk_actor/                # Agente autónomo para `pystk2 race`
│   ├── pystk_actor.py        # env_name, get_wrappers(), get_actor()
│   ├── dqn.py                # Red de política
│   ├── wrappers.py           # Adaptador de estado/acciones, recompensa, atascos, pistas
│   └── pystk_actor.pth       # Pesos entrenados
└── tools/windows/
    ├── arreglar_dlls_pystk2.py   # Arregla "DLL load failed while importing pystk2"
    └── diagnostico_pystk2.py     # Muestra qué DLL no puede cargar pystk2
```

## Instalación

Necesita Python 3.10–3.14 (64 bits).

```bash
git clone https://github.com/XDim11/DQN_supertuxkart.git
cd DQN_supertuxkart
conda create -n dqn python=3.11
conda activate dqn
```

1. Instala primero PyTorch, eligiendo tu sistema y CUDA o CPU en <https://pytorch.org/get-started/locally>.
2. Instala el resto:
   ```bash
   pip install -r requirements.txt
   ```
3. **Solo en Windows:** si `python -c "import pystk2"` falla con `DLL load failed`, ejecuta:
   ```bash
   python tools/windows/arreglar_dlls_pystk2.py
   ```

La primera vez que arranca SuperTuxKart, descarga los recursos del juego.

## Inicio rápido

Prueba el agente ya entrenado:

```bash
pystk2 race stk_actor --track lighthouse --num-karts 3
```

O entrena el tuyo:

```bash
python prueba_entorno.py                  # 1. el kart conduce al azar en una ventana
python -m stk_actor.dqn                   # 2. comprobación de la red
python agent.py cartpole1 --train         # 3. validar el algoritmo en CartPole
python agent.py supertuxkart2 --train     # 4. entrenar en una pista
python agent.py supertuxkart2             # 5. ver al agente conducir (sin exploración)
```

El entrenamiento va sin gráficos. Añade `--render` para verlo y páralo con `Ctrl+C`. En `runs/` se guardan los logs, el mejor modelo, un checkpoint y un gráfico de recompensa y épsilon. El entrenamiento sobrescribe `stk_actor/pystk_actor.pth` cada vez que encuentra un modelo mejor.

## Perfiles de entrenamiento

| Perfil | Descripción |
|---|---|
| `cartpole1` | CartPole, para depurar el algoritmo |
| `supertuxkart1` | SuperTuxKart con la recompensa original del entorno, una pista |
| `supertuxkart2` | Recompensa mejorada, una pista |
| `supertuxkart3` | Recompensa mejorada, todas las pistas (o una lista); mejor modelo según la media de 20 episodios |
| `supertuxkart4` | Como `supertuxkart3`, y además premia nitro y cajas regalo y castiga los plátanos |
| `supertuxkart5` | Como `supertuxkart4` con un modelo mejorado: Double DQN, pérdida Huber y 2 capas ocultas de 256. Se entrena de cero |

## Continuar un entrenamiento

```bash
python agent.py supertuxkart3 --train --continuar                     # desde runs/<perfil>_checkpoint.pt
python agent.py supertuxkart3 --train --continuar runs/supertuxkart2_checkpoint.pt
python agent.py supertuxkart3 --train --continuar --epsilon 0.02 --epsilon-min 0.02
python agent.py supertuxkart3 --modelo stk_actor/pystk_actor.pth      # ver conducir un modelo concreto
```

- El checkpoint se actualiza al final de cada episodio. La memoria de experiencias no se guarda.
- Antes de cada entrenamiento, los modelos existentes se copian a `runs/copias/<perfil>_<fecha>/`.

## Entrenar en varias pistas

En el perfil `supertuxkart3`:

```yaml
pistas: null                                # una pista al azar entre todas las del juego
# pistas: [lighthouse, zengarden, hacienda] # o solo estas pistas
modo_pistas: aleatorio                      # o "rotar" (por orden) si usas una lista
```

Ejecuta `python listar_pistas.py` para ver los nombres válidos. Cada línea del entrenamiento muestra la pista del episodio.

## Objetos de la pista (perfil `supertuxkart4`)

El entorno no marca ninguno de estos sucesos, así que se detectan comparando dos pasos seguidos:

| Suceso | Cómo se detecta |
|---|---|
| Coger nitro | Sube `energy` (la reserva de nitro) |
| Coger caja regalo | `powerup_type` pasa de nada a un objeto, o sube `powerup_count` |
| Pisar un plátano | El juego le pone al kart un paracaídas, un yunque o una bomba (`Attachment::hitBanana` en el código de SuperTuxKart) |

Los premios por recoger solo cuentan si el kart avanza y tienen un tope por episodio, para que no aprenda a dar vueltas sobre objetos que reaparecen. Cada línea del entrenamiento muestra los contadores (`plátanos 1 nitros 3 cajas 2`) y cada 50 episodios el log muestra las medias. Para saber si aprende a esquivar plátanos, fíjate en esas cifras, no en la recompensa total.

```bash
python prueba_entorno.py --recompensa --pasos 1500        # avisos NITRO / CAJA / PLÁTANO en la ventana
python agent.py supertuxkart4 --train --continuar runs/supertuxkart3_checkpoint.pt --epsilon 0.1
python agent.py supertuxkart4 --train --continuar         # las siguientes veces
```

El paracaídas que lanza un rival también cuenta como "plátano", porque tiene el mismo efecto sobre el kart.

## Modelo mejorado (perfil `supertuxkart5`)

| Opción en `hyperparameters.yml` | Qué hace |
|---|---|
| `double_dqn: true` | La red de política elige la mejor acción siguiente y la red objetivo la valora. Evita sobreestimar los valores Q. |
| `loss: huber` | Pérdida Huber (SmoothL1) en vez de MSE: las recompensas grandes y puntuales (meta, plátanos) no dominan el entrenamiento. |
| `capas_ocultas: 2` | Dos capas ocultas (de `fc1_nodes` neuronas cada una) en vez de una. |
| `dueling: true` | Dueling DQN: Q = V(s) + A(s, a) − media(A). Desactivado por defecto, para probarlo después. |

Sin estas opciones, la red y el entrenamiento son exactamente los del tutorial. La arquitectura se guarda con los pesos y se detecta sola al cargar, así que todos los modelos antiguos siguen funcionando con `--modelo`, `evaluar.py` y `pystk2 race`. Un modelo de otra arquitectura no se puede continuar con `--continuar`, por eso `supertuxkart5` se entrena de cero:

```bash
python agent.py supertuxkart5 --train
```

## Evaluación

La recompensa de entrenamiento no sirve para comparar modelos: incluye acciones al azar, pistas al azar y una recompensa distinta en cada perfil. `evaluar.py` hace las **mismas carreras** (mismas pistas y semillas, y por tanto la misma salida) con cada modelo y sin exploración:

```bash
python evaluar.py                                            # el agente de stk_actor/
python evaluar.py runs/supertuxkart4.pt runs/supertuxkart5.pt   # comparar dos modelos
python evaluar.py --pistas lighthouse zengarden --carreras 5 --dificultad 2
```

Muestra una tabla por pista y un resumen con carreras terminadas (%), posición media, progreso medio, tiempo medio de las terminadas y plátanos, nitros y cajas por carrera. Los resultados se guardan en `runs/evaluaciones/`.

## Carreras

```bash
pystk2 race stk_actor --track lighthouse --num-karts 3
pystk2 race stk_actor ruta/a/pystk2-gymnasium/examples/heuristic_agent --output resultados.json
```

El agente heurístico está en la carpeta `examples/` del [repositorio de pystk2-gymnasium](https://github.com/bpiwowar/pystk2-gymnasium). Opciones útiles: `--laps 2`, `--hide` (sin gráficos) y `--record carrera.mp4` (requiere `pip install "pystk2-gymnasium[record]"`). Para compartir el agente, comprime la carpeta `stk_actor` y ejecuta `pystk2 race stk_actor.zip`.

## Solución de problemas (Windows)

| Error | Solución |
|---|---|
| `DLL load failed while importing pystk2` | El paquete de Windows de PySuperTuxKart2 0.7.4 no incluye algunas de sus librerías (SDL2, zlib, curl…). `python tools/windows/arreglar_dlls_pystk2.py` las descarga de las [dependencias de SuperTuxKart 1.5 para Windows](https://github.com/supertuxkart/dependencies/releases/tag/1.5) y las instala junto a pystk2. `tools/windows/diagnostico_pystk2.py` (requiere `pip install pefile`) muestra cuáles faltan. |
| `OMP: Error #15 … libiomp5md.dll already initialized` | Hay dos copias de OpenMP (Anaconda + PyTorch). Renombra `envs\dqn\Library\bin\libiomp5md.dll` o define `KMP_DUPLICATE_LIB_OK=TRUE` (el propio mensaje de Intel avisa de que puede provocar cierres o resultados incorrectos). |
| `EOFError` / `BrokenPipeError` en `env.reset()` → `warmup_race` | El proceso de SuperTuxKart se ha cerrado al cargar una pista (más probable con `--render`). El entrenamiento reinicia el juego solo y conserva la red y la memoria de experiencias. Si una pista falla dos veces, se salta el resto del entrenamiento y el log dice cuál es. Para saltarla siempre, añádela a `pistas_excluidas`. Entrena sin `--render`. |
| `conda` no se reconoce en la terminal de VS Code | Ejecuta `conda init powershell` desde Anaconda Prompt y reinicia VS Code, o llama directamente a `envs\dqn\python.exe`. |

## Siguientes pasos

- Probar `dueling: true` en `supertuxkart5`
- Retornos de n pasos y memoria de experiencias con prioridad
- Rivales más difíciles poco a poco (`difficulty` 1 → 2, más karts)
- Varios juegos en paralelo para reunir experiencia más rápido

## Créditos

- Estructura base: serie de vídeos *DQN PyTorch Beginners Tutorial: Flappy Bird*.
- Entorno: [pystk2-gymnasium](https://github.com/bpiwowar/pystk2-gymnasium) y [PySuperTuxKart2](https://github.com/bpiwowar/pystk2).
- Juego: [SuperTuxKart](https://supertuxkart.net).
