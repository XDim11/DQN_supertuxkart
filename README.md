# DQN SuperTuxKart

**English** | [Español](README.es.md)

A Deep Q-Network (DQN) agent written in PyTorch that learns to race in [SuperTuxKart](https://supertuxkart.net) through [pystk2-gymnasium](https://github.com/bpiwowar/pystk2-gymnasium).

The project follows the structure of the *DQN PyTorch Beginners Tutorial: Flappy Bird* video series (experience replay, target network, epsilon-greedy, batch optimization), and adapts every step to a much harder game: continuous racing, many inputs, opponents and several tracks.

## Features

- **Classic DQN** in plain PyTorch: replay memory, target network, epsilon-greedy exploration, gradient clipping.
- **Compact state and action spaces**: SuperTuxKart observations become a single float vector (symlog + one-hot), and 1,120 control combinations are reduced to 10 meaningful actions.
- **Improved reward**: rewards driving well (progress, overtaking) and penalizes leaving the track, driving the wrong way and getting stuck.
- **Multi-track training** from a list of tracks (random or round-robin), or from every track in the game.
- **Resumable training**: a full checkpoint every episode (weights, optimizer, epsilon, history) and automatic backups before each run.
- **Official agent format**: the trained agent in `stk_actor/` races with the game's own command, `pystk2 race`, against bots or other agents.
- **VS Code ready**: run and debug configurations for every step.

## How it works

| | Flappy Bird (tutorial) | SuperTuxKart (this project) |
|---|---|---|
| Environment | `FlappyBird-v0` | `supertuxkart/flattened_multidiscrete-v0` |
| State | 12 numbers | Distances, speed, angles to the track, nearby items and karts, power-ups… flattened into one vector |
| Actions | 2 (flap / no flap) | 10: straight, soft and hard turns, brake, drift left/right, nitro, fire |
| Episode end | Bird dies | Race finished, 1,500 steps (150 s), or stuck for 10 s |
| Optimization | Once per episode | Every 4 steps (a race is up to 1,500 steps) |

### Reward (profiles `supertuxkart2` and `supertuxkart3`)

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

All values are configurable in `hyperparameters.yml`. Races with `pystk2 race` are not affected: the reward is only used for training.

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
├── agent.py                 # DQN agent: training, testing, checkpoints, plots
├── experience_replay.py     # Replay memory (deque)
├── hyperparameters.yml      # Profiles: cartpole1, supertuxkart1/2/3
├── prueba_entorno.py        # Random-action test of the environment
├── listar_pistas.py         # Lists available track names
├── carrera.py               # Runs `pystk2 race stk_actor` (handy from VS Code)
├── diagnostico_pystk2.py    # Windows: finds DLLs missing for pystk2
├── requirements.txt
├── .vscode/launch.json      # Run/debug configurations
└── stk_actor/               # Self-contained agent for `pystk2 race`
    ├── pystk_actor.py       # env_name, get_wrappers(), get_actor()
    ├── dqn.py               # Policy network
    ├── wrappers.py          # State/action adapter, reward, stuck detector, track selector
    └── pystk_actor.pth      # Trained weights (created by training)
```

## Installation

Requires Python 3.10–3.14 (64-bit).

```bash
conda create -n dqn python=3.11
conda activate dqn
```

1. Install PyTorch first, picking your OS and CUDA/CPU at <https://pytorch.org/get-started/locally>.
2. Install the rest:
   ```bash
   pip install -r requirements.txt
   ```

The first time SuperTuxKart starts, it downloads the game assets.

## Quick start

```bash
python prueba_entorno.py                  # 1. the kart drives randomly in a window
python -m stk_actor.dqn                   # 2. network sanity check
python agent.py cartpole1 --train         # 3. validate the algorithm on CartPole
python agent.py supertuxkart2 --train     # 4. train on one track
python agent.py supertuxkart2             # 5. watch the agent drive (no exploration)
pystk2 race stk_actor --track lighthouse  # 6. race against bots
```

Training runs without graphics. Add `--render` to watch it, and stop with `Ctrl+C`. Logs, the best model and a reward/epsilon plot are saved in `runs/`.

## Training profiles

| Profile | Description |
|---|---|
| `cartpole1` | CartPole, to debug the algorithm |
| `supertuxkart1` | SuperTuxKart with the environment's original reward, one track |
| `supertuxkart2` | Improved reward, one track |
| `supertuxkart3` | Improved reward, several tracks; best model chosen by the mean of 20 episodes |

## Resuming training

```bash
python agent.py supertuxkart2 --train --continuar                     # from runs/<profile>_checkpoint.pt
python agent.py supertuxkart3 --train --continuar runs/supertuxkart2_checkpoint.pt
python agent.py supertuxkart2 --train --continuar --epsilon 0.02 --epsilon-min 0.02
python agent.py supertuxkart2 --modelo runs/copias/<folder>/supertuxkart2.pt   # test a saved model
```

- The checkpoint is updated after every episode. The replay memory is not saved.
- Before every training run, existing models are copied to `runs/copias/<profile>_<date>/`.

## Multi-track training

In the `supertuxkart3` profile:

```yaml
pistas: [lighthouse, zengarden, hacienda]   # or null = every track in the game
modo_pistas: aleatorio                      # or "rotar" (round-robin)
```

Run `python listar_pistas.py` to see valid names. Each training line shows the current track. To check generalization, race on a track that is not in the list.

## Racing and evaluation

```bash
pystk2 race stk_actor --track lighthouse --num-karts 3
pystk2 race stk_actor path/to/pystk2-gymnasium/examples/heuristic_agent --output results.json
```

Useful options: `--laps 2`, `--hide` (no graphics) and `--record race.mp4` (needs `pip install "pystk2-gymnasium[record]"`). To share the agent, zip the `stk_actor` folder and run `pystk2 race stk_actor.zip`.

## Troubleshooting (Windows)

| Error | Fix |
|---|---|
| `DLL load failed while importing pystk2` | The PySuperTuxKart2 0.7.4 Windows wheel ships without some of its libraries (SDL2, zlib, curl…). Run `python diagnostico_pystk2.py` to list the missing ones and copy them next to `pystk2*.pyd` in `site-packages`. They come from the [SuperTuxKart 1.5 Windows dependencies](https://github.com/supertuxkart/dependencies/releases/tag/1.5). |
| `OMP: Error #15 … libiomp5md.dll already initialized` | Two OpenMP runtimes (Anaconda + PyTorch). Rename `envs\dqn\Library\bin\libiomp5md.dll`, or set `KMP_DUPLICATE_LIB_OK=TRUE` (Intel's own error message warns this may cause crashes or wrong results). |
| `conda` not recognized in the VS Code terminal | Run `conda init powershell` from Anaconda Prompt and restart VS Code, or call `envs\dqn\python.exe` directly. |

## Next steps

- Double DQN and Dueling DQN (later videos of the tutorial)
- Prioritized experience replay
- Larger network or frame stacking for better anticipation of curves

## Credits

- Base structure: *DQN PyTorch Beginners Tutorial: Flappy Bird* video series.
- Environment: [pystk2-gymnasium](https://github.com/bpiwowar/pystk2-gymnasium) and [PySuperTuxKart2](https://github.com/bpiwowar/pystk2).
- Game: [SuperTuxKart](https://supertuxkart.net).
