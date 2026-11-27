# DQN SuperTuxKart

**English** | [Español](README.es.md)

A Deep Q-Network (DQN) agent written in PyTorch that learns to race in [SuperTuxKart](https://supertuxkart.net) through [pystk2-gymnasium](https://github.com/bpiwowar/pystk2-gymnasium).

The project follows the structure of the *DQN PyTorch Beginners Tutorial: Flappy Bird* video series (experience replay, target network, epsilon-greedy, batch optimization), and adapts every step to a much harder game: continuous racing, many inputs, opponents and dozens of tracks.

![Training curve](docs/training_curve.png)

## Features

- **DQN in plain PyTorch**: replay memory, target network, epsilon-greedy exploration and gradient clipping, plus optional **Double DQN**, **Huber loss**, **two hidden layers** and **Dueling DQN**.
- **Compact state and action spaces**: SuperTuxKart observations become a single 160-value vector (symlog + one-hot), and 1,120 control combinations are reduced to 10 meaningful actions.
- **Improved reward**: rewards driving well (progress, overtaking, picking up nitro and gift boxes) and penalizes leaving the track, driving the wrong way, hitting bananas and getting stuck.
- **Multi-track training** from a list of tracks (random or round-robin), or from every track in the game.
- **Resumable training**: a full checkpoint every episode (weights, optimizer, epsilon, history) and automatic backups before each run.
- **Official agent format**: the trained agent in `stk_actor/` races with the game's own command, `pystk2 race`, against bots or other agents. A trained model is included.
- **Fixed evaluation** (`evaluar.py`): the same greedy races (tracks and seeds) for every model, to compare them with real metrics.
- **VS Code ready**: run and debug configurations for every step.

## Results

The included agent (`stk_actor/pystk_actor.pth`) was trained for **9,563 episodes (6.7 million steps)**, first on one track, then on 6 tracks, and finally on every track in the game:

| Phase | Episodes | Mean reward per episode |
|---|---|---|
| Start (random actions) | first 20 | −44 |
| 1 track (`supertuxkart2`) | 0–265 | 96 (last 50) |
| 6 tracks (`supertuxkart3`) | 266–8,619 | 112 |
| All tracks (`supertuxkart3`, `pistas: null`) | 8,620–9,562 | 121 |

The reward is the improved reward described below, so these figures are not comparable with the environment's default reward. In a sample race against the repository's heuristic agent on `stk_enterprise`, a track chosen at random, the DQN agent finished 2nd and the heuristic agent 3rd. That is a single race, not a benchmark.

## How it works

| | Flappy Bird (tutorial) | SuperTuxKart (this project) |
|---|---|---|
| Environment | `FlappyBird-v0` | `supertuxkart/flattened_multidiscrete-v0` |
| State | 12 numbers | 160 values: distances, speed, angles to the track, nearby items and karts, power-ups… |
| Actions | 2 (flap / no flap) | 10: straight, soft and hard turns, brake, drift left/right, nitro, fire |
| Network | 1 hidden layer | 1 hidden layer of 512 (`supertuxkart1`–`4`) or 2 of 256 with Double DQN + Huber (`supertuxkart5`) |
| Episode end | Bird dies | Race finished, 1,500 steps (150 s), or stuck for 10 s |
| Optimization | Once per episode | Every 4 steps (a race is up to 1,500 steps) |

### Reward (profiles `supertuxkart2`, `supertuxkart3` and `supertuxkart4`)

The environment's default reward gives up to +2 *per step* for race position, about 10× more than for driving forward. Position mostly depends on the random starting grid. The `RecompensaMejorada` wrapper replaces it during training:

| Event | Reward |
|---|---|
| Progress along the track | + meters / 10 per step |
| Overtake / being overtaken | +1 / −1 |
| Time | −0.01 per step |
| Off track | −0.2 per step |
| Wrong direction (moving backwards 3 steps in a row) | −0.5 per step |
| Stuck (no progress for 10 s, episode ends) | −1 |
| Finish line | +10, plus up to +10 depending on final position |
| *`supertuxkart4` only:* pick up nitro / gift box | +0.3 (only while moving forward, at most 5 per episode) |
| *`supertuxkart4` only:* hit a banana | −1 |

All values are configurable in `recompensa_params` in `hyperparameters.yml`. Penalties (`castigo_*`) are written as positive numbers and subtracted by the code; rewards (`premio_*`) are added. A negative `castigo_*` would turn the penalty into a reward. Races with `pystk2 race` are not affected: the reward is only used for training.

### Tutorial mapping

| Tutorial step | File |
|---|---|
| Videos 1-3: environment, network, replay memory, hyperparameters | `prueba_entorno.py`, `stk_actor/dqn.py`, `experience_replay.py`, `hyperparameters.yml` |
| Videos 4-5: epsilon-greedy, target network, debugging | `agent.py`, `.vscode/launch.json` |
| Videos 6-7: batch optimization | `agent.py` → `optimize()` |
| Video 8: logs, best model, plots, `--train` | `agent.py`, `runs/` |
| Choosing a simple state (Flappy Bird without LIDAR) | `stk_actor/wrappers.py` → `KartDQNWrapper` |

## Project structure

```
├── agent.py                  # DQN agent: training, testing, checkpoints, plots
├── evaluar.py                # Fixed greedy races to compare models
├── experience_replay.py      # Replay memory (deque)
├── hyperparameters.yml       # Profiles: cartpole1, supertuxkart1/2/3/4/5
├── prueba_entorno.py         # Random-action test of the environment
├── listar_pistas.py          # Lists available track names
├── carrera.py                # Runs `pystk2 race stk_actor` (handy from VS Code)
├── requirements.txt
├── .vscode/launch.json       # Run/debug configurations
├── docs/training_curve.png
├── stk_actor/                # Self-contained agent for `pystk2 race`
│   ├── pystk_actor.py        # env_name, get_wrappers(), get_actor()
│   ├── dqn.py                # Policy network
│   ├── wrappers.py           # State/action adapter, reward, stuck detector, track selector
│   └── pystk_actor.pth       # Trained weights
└── tools/windows/
    ├── arreglar_dlls_pystk2.py   # Fixes "DLL load failed while importing pystk2"
    └── diagnostico_pystk2.py     # Lists the DLLs pystk2 cannot load
```

The code and comments are in Spanish.

## Installation

Requires Python 3.10–3.14 (64-bit).

```bash
git clone https://github.com/XDim11/DQN_supertuxkart.git
cd DQN_supertuxkart
conda create -n dqn python=3.11
conda activate dqn
```

1. Install PyTorch first, picking your OS and CUDA/CPU at <https://pytorch.org/get-started/locally>.
2. Install the rest:
   ```bash
   pip install -r requirements.txt
   ```
3. **Windows only:** if `python -c "import pystk2"` fails with `DLL load failed`, run:
   ```bash
   python tools/windows/arreglar_dlls_pystk2.py
   ```

The first time SuperTuxKart starts, it downloads the game assets.

## Quick start

Try the included trained agent:

```bash
pystk2 race stk_actor --track lighthouse --num-karts 3
```

Or train your own:

```bash
python prueba_entorno.py                  # 1. the kart drives randomly in a window
python -m stk_actor.dqn                   # 2. network sanity check
python agent.py cartpole1 --train         # 3. validate the algorithm on CartPole
python agent.py supertuxkart2 --train     # 4. train on one track
python agent.py supertuxkart2             # 5. watch the agent drive (no exploration)
```

Training runs without graphics. Add `--render` to watch it, and stop with `Ctrl+C`. Logs, the best model, a checkpoint and a reward/epsilon plot are saved in `runs/`. Training overwrites `stk_actor/pystk_actor.pth` whenever it finds a better model.

## Training profiles

| Profile | Description |
|---|---|
| `cartpole1` | CartPole, to debug the algorithm |
| `supertuxkart1` | SuperTuxKart with the environment's original reward, one track |
| `supertuxkart2` | Improved reward, one track |
| `supertuxkart3` | Improved reward, all tracks (or a list); best model chosen by the mean of 20 episodes |
| `supertuxkart4` | Like `supertuxkart3`, plus rewards for nitro and gift boxes and a penalty for bananas |
| `supertuxkart5` | Like `supertuxkart4` with an improved model: Double DQN, Huber loss and 2 hidden layers of 256. Trains from scratch |

## Resuming training

```bash
python agent.py supertuxkart3 --train --continuar                     # from runs/<profile>_checkpoint.pt
python agent.py supertuxkart3 --train --continuar runs/supertuxkart2_checkpoint.pt
python agent.py supertuxkart3 --train --continuar --epsilon 0.02 --epsilon-min 0.02
python agent.py supertuxkart3 --modelo stk_actor/pystk_actor.pth      # watch a given model
```

- The checkpoint is updated after every episode. The replay memory is not saved.
- Before every training run, existing models are copied to `runs/copias/<profile>_<date>/`.

## Multi-track training

In the `supertuxkart3` profile:

```yaml
pistas: null                                # a random track from the whole game
# pistas: [lighthouse, zengarden, hacienda] # or only these tracks
modo_pistas: aleatorio                      # or "rotar" (round-robin) when using a list
```

Run `python listar_pistas.py` to see valid names. Each training line shows the current track.

## Track items (profile `supertuxkart4`)

None of these events is flagged by the environment, so they are detected by comparing two consecutive steps:

| Event | Detection |
|---|---|
| Nitro picked up | `energy` (nitro reserve) goes up |
| Gift box picked up | `powerup_type` goes from nothing to an item, or `powerup_count` goes up |
| Banana hit | The game attaches a parachute, anvil or bomb to the kart (`Attachment::hitBanana` in the SuperTuxKart source) |

Pickup rewards only count while moving forward and are capped per episode, so the agent cannot farm items that respawn. Each training line shows the counts (`plátanos 1 nitros 3 cajas 2`), and every 50 episodes the log shows the averages. Use these figures, not the total reward, to check whether the agent learns to avoid bananas.

```bash
python prueba_entorno.py --recompensa --pasos 1500        # NITRO / CAJA / PLÁTANO alerts in the window
python agent.py supertuxkart4 --train --continuar runs/supertuxkart3_checkpoint.pt --epsilon 0.1
python agent.py supertuxkart4 --train --continuar         # next times
```

An opponent's parachute power-up also counts as a "banana", since it has the same effect on the kart.

## Improved model (profile `supertuxkart5`)

| Option in `hyperparameters.yml` | What it does |
|---|---|
| `double_dqn: true` | The policy network picks the best next action and the target network values it. Avoids overestimating Q values. |
| `loss: huber` | Huber (SmoothL1) loss instead of MSE: large, rare rewards (finish line, bananas) do not dominate training. |
| `capas_ocultas: 2` | Two hidden layers (`fc1_nodes` neurons each) instead of one. |
| `dueling: true` | Dueling DQN: Q = V(s) + A(s, a) − mean(A). Off by default, to try later. |

Without these options the network and training are exactly those of the tutorial. The architecture is saved with the weights and is detected automatically when loading, so every old model still works with `--modelo`, `evaluar.py` and `pystk2 race`. A model with a different architecture cannot be resumed with `--continuar`, so `supertuxkart5` trains from scratch:

```bash
python agent.py supertuxkart5 --train
```

## Evaluation

The training reward is not a good way to compare models: it includes random actions, random tracks and a different reward per profile. `evaluar.py` runs the **same races** (same tracks and seeds, hence the same starting grid) with each model and no exploration:

```bash
python evaluar.py                                            # the agent in stk_actor/
python evaluar.py runs/supertuxkart4.pt runs/supertuxkart5.pt   # compare two models
python evaluar.py --pistas lighthouse zengarden --carreras 5 --dificultad 2
```

It prints a table per track and a summary with finished races (%), mean position, mean progress, mean time of finished races and bananas, nitros and gift boxes per race. Results are saved in `runs/evaluaciones/`.

## Racing

```bash
pystk2 race stk_actor --track lighthouse --num-karts 3
pystk2 race stk_actor path/to/pystk2-gymnasium/examples/heuristic_agent --output results.json
```

The heuristic agent is in the `examples/` folder of the [pystk2-gymnasium repository](https://github.com/bpiwowar/pystk2-gymnasium). Useful options: `--laps 2`, `--hide` (no graphics) and `--record race.mp4` (needs `pip install "pystk2-gymnasium[record]"`). To share the agent, zip the `stk_actor` folder and run `pystk2 race stk_actor.zip`.

## Troubleshooting (Windows)

| Error | Fix |
|---|---|
| `DLL load failed while importing pystk2` | The PySuperTuxKart2 0.7.4 Windows wheel ships without some of its libraries (SDL2, zlib, curl…). `python tools/windows/arreglar_dlls_pystk2.py` downloads them from the [SuperTuxKart 1.5 Windows dependencies](https://github.com/supertuxkart/dependencies/releases/tag/1.5) and installs them next to pystk2. `tools/windows/diagnostico_pystk2.py` (needs `pip install pefile`) lists the missing ones. |
| `OMP: Error #15 … libiomp5md.dll already initialized` | Two OpenMP runtimes (Anaconda + PyTorch). Rename `envs\dqn\Library\bin\libiomp5md.dll`, or set `KMP_DUPLICATE_LIB_OK=TRUE` (Intel's own error message warns this may cause crashes or wrong results). |
| `EOFError` / `BrokenPipeError` in `env.reset()` → `warmup_race` | The SuperTuxKart process closed while loading a track (more likely with `--render`). Training now restarts the game automatically and keeps the network and replay memory; a track that crashes twice is skipped for the rest of the run and the log names it. To skip it permanently, add it to `pistas_excluidas`. Train without `--render`. |
| `conda` not recognized in the VS Code terminal | Run `conda init powershell` from Anaconda Prompt and restart VS Code, or call `envs\dqn\python.exe` directly. |

## Next steps

- Try `dueling: true` in `supertuxkart5`
- n-step returns and prioritized experience replay
- Harder opponents step by step (`difficulty` 1 → 2, more karts)
- Several games in parallel to collect experience faster

## Credits

- Base structure: *DQN PyTorch Beginners Tutorial: Flappy Bird* video series.
- Environment: [pystk2-gymnasium](https://github.com/bpiwowar/pystk2-gymnasium) and [PySuperTuxKart2](https://github.com/bpiwowar/pystk2).
- Game: [SuperTuxKart](https://supertuxkart.net).
