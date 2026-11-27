"""Agente DQN (estructura del tutorial "DQN PyTorch Beginners Tutorial: Flappy Bird")
adaptado a SuperTuxKart con pystk2-gymnasium.

Uso:
    python agent.py cartpole1 --train        # depurar en CartPole (vídeos 1-3, fase 4)
    python agent.py cartpole1                # probar el modelo guardado
    python agent.py supertuxkart1 --train    # entrenar en SuperTuxKart
    python agent.py supertuxkart1            # ver al agente conducir (con ventana)

Continuar un entrenamiento guardado:
    python agent.py supertuxkart1 --train --continuar                 # el último punto guardado
    python agent.py supertuxkart1 --train --continuar runs/copias/.../supertuxkart1.pt
    python agent.py supertuxkart1 --train --continuar --epsilon 0.2   # con más exploración

Antes de cada entrenamiento se copia lo que haya en runs/ (y stk_actor/pystk_actor.pth)
a runs/copias/<perfil>_<fecha>/, así nunca se pierde un modelo bueno.

Al entrenar en SuperTuxKart, el mejor modelo se guarda también en
stk_actor/pystk_actor.pth para competir con `pystk2 race stk_actor`.
"""

import argparse
import itertools
import os
import random
import shutil
import time
from datetime import datetime, timedelta

import gymnasium as gym
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from torch import nn

from stk_actor.dqn import DQN, cargar_archivo, cargar_red, pesos_de
from experience_replay import ReplayMemory

# Carpeta para logs, modelos y gráficos (vídeo 8, fase 1)
DATE_FORMAT = "%m-%d %H:%M:%S"
RUNS_DIR = "runs"
os.makedirs(RUNS_DIR, exist_ok=True)

# 'Agg' genera los gráficos en archivo sin abrir ventanas
matplotlib.use("Agg")

# GPU si está disponible, si no CPU (vídeos 1-3, fase 8)
device = "cuda" if torch.cuda.is_available() else "cpu"

# Pesos del agente para `pystk2 race` (los lee stk_actor/pystk_actor.py)
ACTOR_FILE = os.path.join("stk_actor", "pystk_actor.pth")


def make_env(
    env_id,
    render,
    env_make_params,
    wrapper_params,
    recompensa_params=None,
    pistas=None,
    modo_pistas="aleatorio",
    pistas_excluidas=None,
):
    """Crea el entorno. Para SuperTuxKart añade el adaptador KartDQNWrapper."""
    render_mode = "human" if render else None

    if env_id.startswith("supertuxkart/"):
        import pystk2_gymnasium  # noqa: F401  (registra los entornos supertuxkart/*)
        from pystk2_gymnasium import AgentSpec
        from stk_actor import pystk_actor
        from stk_actor.wrappers import DetectorAtasco, RecompensaMejorada, SelectorPistas

        assert env_id == pystk_actor.env_name, (
            f"El agente de stk_actor/ usa {pystk_actor.env_name}, no {env_id}"
        )
        env = gym.make(
            env_id,
            render_mode=render_mode,
            agent=AgentSpec(use_ai=False, name=pystk_actor.player_name),
            **env_make_params,
        )
        # Elige la pista de cada episodio de la lista (perfil supertuxkart3) y siempre
        # añade info["pista"]; con pistas=None la elige el propio juego (track del YAML)
        env = SelectorPistas(env, pistas, modo_pistas, pistas_excluidas=pistas_excluidas)
        # Solo para entrenar: recompensa alternativa (perfil supertuxkart2)
        if recompensa_params:
            env = RecompensaMejorada(env, **recompensa_params)
        # Los mismos wrappers que aplicará `pystk2 race` al competir
        for wrapper in pystk_actor.get_wrappers():
            env = wrapper(env)
        # Solo para entrenar: cortar el episodio si el kart se atasca
        return DetectorAtasco(env, **wrapper_params)

    return gym.make(env_id, render_mode=render_mode, **env_make_params)


# Errores que aparecen cuando el proceso del juego (SuperTuxKart) se cierra de golpe
ERRORES_JUEGO = (EOFError, ConnectionError)
# Reinicios seguidos del juego antes de rendirse
MAX_CAIDAS_SEGUIDAS = 5


def cerrar_seguro(env):
    """Cierra el entorno sin fallar aunque el proceso del juego ya no exista."""
    try:
        env.close()
    except Exception:
        pass
    try:
        # Evita un segundo BrokenPipeError cuando Python destruya el entorno
        env.unwrapped._stk = None
    except Exception:
        pass


def pista_en_curso(env):
    """Pista que se estaba cargando o jugando (la guarda SelectorPistas)."""
    actual = env
    while actual is not None:
        if hasattr(actual, "ultima_pista"):
            return actual.ultima_pista
        actual = getattr(actual, "env", None)
    return None


class Agent:
    # Vídeos 1-3, fase 12: cargar la configuración del YAML
    def __init__(self, hyperparameter_set):
        with open("hyperparameters.yml", "r", encoding="utf-8") as file:
            all_hyperparameter_sets = yaml.safe_load(file)
            hyperparameters = all_hyperparameter_sets[hyperparameter_set]

        self.hyperparameter_set = hyperparameter_set

        self.env_id = hyperparameters["env_id"]
        self.learning_rate_a = hyperparameters["learning_rate_a"]
        self.discount_factor_g = hyperparameters["discount_factor_g"]
        self.network_sync_rate = hyperparameters["network_sync_rate"]
        self.replay_memory_size = hyperparameters["replay_memory_size"]
        self.mini_batch_size = hyperparameters["mini_batch_size"]
        self.epsilon_init = hyperparameters["epsilon_init"]
        self.epsilon_decay = hyperparameters["epsilon_decay"]
        self.epsilon_min = hyperparameters["epsilon_min"]
        self.stop_on_reward = hyperparameters["stop_on_reward"]
        self.fc1_nodes = hyperparameters["fc1_nodes"]
        # Mejoras del modelo (perfil supertuxkart5). Por defecto, la DQN del tutorial.
        self.capas_ocultas = int(hyperparameters.get("capas_ocultas", 1))  # 1 o 2
        self.dueling = bool(hyperparameters.get("dueling", False))  # Dueling DQN
        self.double_dqn = bool(hyperparameters.get("double_dqn", False))  # Double DQN
        self.tipo_perdida = hyperparameters.get("loss", "mse")  # "mse" o "huber"
        # Cada cuántos pasos se optimiza la red (ver README: cambio respecto al vídeo)
        self.optimize_every_steps = hyperparameters.get("optimize_every_steps", 1)
        self.max_grad_norm = hyperparameters.get("max_grad_norm", 10.0)
        self.env_make_params = hyperparameters.get("env_make_params", {}) or {}
        self.wrapper_params = hyperparameters.get("wrapper_params", {}) or {}
        self.recompensa_params = hyperparameters.get("recompensa_params", {}) or {}
        # Varias pistas (lista) y cómo elegirlas: "aleatorio" o "rotar"
        self.pistas = hyperparameters.get("pistas") or None
        self.modo_pistas = hyperparameters.get("modo_pistas", "aleatorio")
        # Pistas que no se usan (p. ej. porque cierran el juego). Si una pista hace
        # caer el juego dos veces durante el entrenamiento, se añade aquí sola.
        self.pistas_excluidas = list(hyperparameters.get("pistas_excluidas") or [])
        # El "mejor modelo" se decide por la media de los últimos N episodios.
        # Con una pista basta 1 (como el vídeo); con varias, la recompensa depende
        # mucho de la pista que toque y conviene promediar.
        self.media_mejor_modelo = max(1, int(hyperparameters.get("media_mejor_modelo", 1)))

        # Vídeos 4-5, fase 8: función de pérdida y optimizador
        # Huber (SmoothL1) es menos sensible a recompensas grandes y puntuales
        # (meta, plátanos) que el error cuadrático (MSE) del tutorial
        if self.tipo_perdida == "huber":
            self.loss_fn = nn.SmoothL1Loss()
        elif self.tipo_perdida == "mse":
            self.loss_fn = nn.MSELoss()
        else:
            raise ValueError("loss debe ser 'mse' o 'huber'")
        self.optimizer = None

        # Rutas de salida (vídeo 8, fase 1)
        self.LOG_FILE = os.path.join(RUNS_DIR, f"{self.hyperparameter_set}.log")
        self.MODEL_FILE = os.path.join(RUNS_DIR, f"{self.hyperparameter_set}.pt")
        self.GRAPH_FILE = os.path.join(RUNS_DIR, f"{self.hyperparameter_set}.png")
        # Punto de guardado completo para continuar (se actualiza en cada episodio)
        self.CHECKPOINT_FILE = os.path.join(RUNS_DIR, f"{self.hyperparameter_set}_checkpoint.pt")

    def es_supertuxkart(self):
        return self.env_id.startswith("supertuxkart/")

    def hacer_copia_de_seguridad(self):
        """Copia los modelos existentes a runs/copias/<perfil>_<fecha>/ antes de entrenar."""
        archivos = [self.MODEL_FILE, self.CHECKPOINT_FILE, self.GRAPH_FILE, self.LOG_FILE]
        if self.es_supertuxkart():
            archivos.append(ACTOR_FILE)
        existentes = [a for a in archivos if os.path.isfile(a)]
        if not existentes:
            return
        fecha = datetime.now().strftime("%Y%m%d_%H%M%S")
        destino = os.path.join(RUNS_DIR, "copias", f"{self.hyperparameter_set}_{fecha}")
        os.makedirs(destino, exist_ok=True)
        for archivo in existentes:
            shutil.copy2(archivo, destino)
        print(f"Copia de seguridad de los modelos anteriores en {destino}")

    def guardar_checkpoint(self, policy_dqn, target_dqn, datos):
        """Guarda todo lo necesario para continuar el entrenamiento más tarde."""
        checkpoint = {
            "policy": policy_dqn.state_dict(),
            "target": target_dqn.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            **datos,
        }
        temporal = self.CHECKPOINT_FILE + ".tmp"
        torch.save(checkpoint, temporal)
        os.replace(temporal, self.CHECKPOINT_FILE)  # evita archivos a medias si se corta

    def cargar_pesos(self, ruta, policy_dqn):
        """Carga en la red los pesos de cualquiera de los tres formatos de archivo."""
        if not os.path.isfile(ruta):
            raise FileNotFoundError(f"No existe el archivo {ruta}")
        datos = cargar_archivo(ruta, device)
        completo = isinstance(datos, dict) and "policy" in datos
        pesos = pesos_de(datos)
        try:
            policy_dqn.load_state_dict(pesos)
        except RuntimeError as e:
            raise RuntimeError(
                f"Los pesos de {ruta} no encajan con la red del perfil. ¿Es de otra "
                f"arquitectura (fc1_nodes, capas_ocultas, dueling) o has cambiado la lista "
                f"ACCIONES desde que se guardaron?\n{e}"
            ) from None
        return datos, completo

    def cargar_para_continuar(self, ruta, policy_dqn, target_dqn):
        """Carga pesos para continuar. Acepta tres formatos:
        - runs/<perfil>_checkpoint.pt: punto de guardado completo (pesos, optimizador,
          épsilon, historial...).
        - runs/<perfil>.pt: solo los pesos de la red (formato del tutorial).
        - stk_actor/pystk_actor.pth: pesos del agente de carreras.
        Devuelve el checkpoint completo o None si el archivo solo tenía pesos.
        """
        if ruta == "auto":
            if os.path.isfile(self.CHECKPOINT_FILE):
                ruta = self.CHECKPOINT_FILE
            elif os.path.isfile(self.MODEL_FILE):
                ruta = self.MODEL_FILE
            else:
                raise FileNotFoundError(
                    f"No hay nada que continuar: no existen {self.CHECKPOINT_FILE} ni {self.MODEL_FILE}"
                )
        datos, completo = self.cargar_pesos(ruta, policy_dqn)

        if completo:
            target_dqn.load_state_dict(datos["target"])
            self.optimizer.load_state_dict(datos["optimizer"])
            # Respetar la tasa de aprendizaje actual del YAML por si la has cambiado
            for grupo in self.optimizer.param_groups:
                grupo["lr"] = self.learning_rate_a
        else:
            target_dqn.load_state_dict(policy_dqn.state_dict())

        if completo and "perfil" not in datos:
            # Checkpoints de versiones anteriores: el perfil se deduce del nombre
            # (runs/<perfil>_checkpoint.pt)
            nombre = os.path.basename(ruta)
            if nombre.endswith("_checkpoint.pt"):
                datos["perfil"] = nombre[: -len("_checkpoint.pt")]

        self.log(f"{datetime.now().strftime(DATE_FORMAT)}: Continuando desde {ruta}")
        return datos if completo else None

    def log(self, message):
        print(message)
        with open(self.LOG_FILE, "a", encoding="utf-8") as file:
            file.write(message + "\n")

    def run(self, is_training=True, render=False, continuar=None, epsilon_inicial=None, modelo=None):
        if is_training:
            self.hacer_copia_de_seguridad()
            start_time = datetime.now()
            last_graph_update_time = start_time
            self.log(f"{start_time.strftime(DATE_FORMAT)}: Empieza el entrenamiento...")

        def crear_env():
            return make_env(
                self.env_id,
                render,
                self.env_make_params,
                self.wrapper_params,
                self.recompensa_params if is_training else None,
                self.pistas,
                self.modo_pistas,
                self.pistas_excluidas,
            )

        def recrear_env():
            """Vuelve a lanzar el juego tras una caída (con reintentos)."""
            for _ in range(3):
                try:
                    return crear_env()
                except ERRORES_JUEGO:
                    time.sleep(5)
            return crear_env()

        env = crear_env()

        try:
            num_actions = int(env.action_space.n)
            num_states = int(env.observation_space.shape[0])
            print(f"Tamaño del estado: {num_states} | Acciones: {num_actions} | Dispositivo: {device}")

            rewards_per_episode = []

            # Red de política (vídeos 1-3, fase 8)
            def crear_red():
                return DQN(
                    num_states, num_actions, self.fc1_nodes, self.capas_ocultas, self.dueling
                ).to(device)

            policy_dqn = crear_red()

            if is_training:
                epsilon = self.epsilon_init
                memory = ReplayMemory(self.replay_memory_size)

                # Red objetivo (vídeos 4-5, fase 6)
                target_dqn = crear_red()
                target_dqn.load_state_dict(policy_dqn.state_dict())

                self.optimizer = torch.optim.Adam(policy_dqn.parameters(), lr=self.learning_rate_a)

                epsilon_history = []
                step_count = 0
                best_reward = -float("inf")
                primer_episodio = 0

                # Continuar desde un archivo guardado
                if continuar:
                    guardado = self.cargar_para_continuar(continuar, policy_dqn, target_dqn)
                    if guardado is not None:
                        # Punto de guardado completo: se recupera todo
                        epsilon = guardado["epsilon"]
                        best_reward = guardado["best_reward"]
                        if guardado.get("perfil") != self.hyperparameter_set:
                            # Viene de otro perfil (otras pistas o recompensa): su "mejor
                            # recompensa" no es comparable, así que se vuelve a calcular
                            best_reward = -float("inf")
                            print(
                                f"El checkpoint es del perfil {guardado.get('perfil', 'anterior')}: "
                                f"el mejor modelo de {self.hyperparameter_set} se calcula de cero"
                            )
                        step_count = guardado["step_count"]
                        rewards_per_episode = list(guardado["rewards_per_episode"])
                        epsilon_history = list(guardado["epsilon_history"])
                        primer_episodio = guardado["episode"] + 1
                    else:
                        # Solo pesos: la red ya sabe algo, así que no se empieza explorando al 100%
                        epsilon = max(self.epsilon_min, 0.1)
                    print(
                        f"Continuando en el episodio {primer_episodio} "
                        f"(la memoria de experiencias empieza vacía)"
                    )

                # --epsilon fija el épsilon de partida (con o sin --continuar)
                if epsilon_inicial is not None:
                    epsilon = epsilon_inicial
                print(f"Épsilon inicial {epsilon:0.3f} | mínimo {self.epsilon_min:0.3f}")
            else:
                # Modo prueba: --modelo RUTA o, por defecto, runs/<perfil>.pt
                # La red se reconstruye a partir de los pesos, así se puede ver
                # cualquier modelo aunque sea de otra arquitectura que el perfil
                ruta_modelo = modelo or self.MODEL_FILE
                if not os.path.isfile(ruta_modelo):
                    raise FileNotFoundError(f"No existe el archivo {ruta_modelo}")
                policy_dqn = cargar_red(ruta_modelo, device)
                if (policy_dqn.state_dim, policy_dqn.action_dim) != (num_states, num_actions):
                    raise RuntimeError(
                        f"{ruta_modelo} espera {policy_dqn.state_dim} entradas y "
                        f"{policy_dqn.action_dim} acciones; el entorno da {num_states} y "
                        f"{num_actions}. ¿Has cambiado la lista ACCIONES?"
                    )
                print(f"Probando el modelo {ruta_modelo} (sin exploración)")

            # Bucle infinito de episodios (vídeos 1-3, fase 10). Ctrl+C para parar.
            historial_objetos = []  # nitros, cajas y plátanos de cada episodio
            caidas_seguidas = 0  # reinicios seguidos del juego
            caidas_por_pista = {}  # cuántas veces ha caído el juego en cada pista
            for episode in itertools.count(primer_episodio if is_training else 0):
                try:
                    state, _ = env.reset()
                    state = torch.tensor(state, dtype=torch.float, device=device)

                    terminated = False
                    truncated = False
                    episode_reward = 0.0
                    recompensa_repo = 0.0  # recompensa original del repo (para comparar perfiles)

                    while not terminated and not truncated and episode_reward < self.stop_on_reward:
                        # Épsilon-greedy (vídeos 4-5, fases 1 y 3)
                        if is_training and random.random() < epsilon:
                            action = env.action_space.sample()
                            action = torch.tensor(action, dtype=torch.int64, device=device)
                        else:
                            with torch.no_grad():
                                action = policy_dqn(state.unsqueeze(dim=0)).squeeze().argmax()

                        new_state, reward, terminated, truncated, info = env.step(action.item())
                        episode_reward += float(reward)
                        if isinstance(info, dict):
                            recompensa_repo += float(info.get("recompensa_original", reward))

                        new_state = torch.tensor(new_state, dtype=torch.float, device=device)
                        reward = torch.tensor(reward, dtype=torch.float, device=device)

                        if is_training:
                            # Se guarda 'terminated' (fin real) y no 'truncated' (corte por tiempo
                            # o atasco): en un corte el futuro sigue existiendo.
                            memory.append((state, action, new_state, reward, terminated))
                            step_count += 1

                            # Optimizar con un lote (vídeos 4-5, fase 7)
                            if (
                                len(memory) > self.mini_batch_size
                                and step_count % self.optimize_every_steps == 0
                            ):
                                mini_batch = memory.sample(self.mini_batch_size)
                                self.optimize(mini_batch, policy_dqn, target_dqn)

                            # Sincronizar red objetivo (vídeos 4-5, fase 6)
                            if step_count % self.network_sync_rate == 0:
                                target_dqn.load_state_dict(policy_dqn.state_dict())

                        state = new_state
                except ERRORES_JUEGO as error:
                    # El proceso del juego se ha cerrado (suele pasar al cargar una
                    # pista, sobre todo con --render). Se reinicia el juego y se sigue:
                    # la red, el optimizador y la memoria de experiencias se conservan.
                    pista = pista_en_curso(env)
                    caidas_seguidas += 1
                    self.log(
                        f"{datetime.now().strftime(DATE_FORMAT)}: El juego se ha cerrado "
                        f"({type(error).__name__}) en la pista {pista or 'desconocida'}. "
                        f"Reiniciando el juego ({caidas_seguidas}/{MAX_CAIDAS_SEGUIDAS})..."
                    )
                    if pista:
                        caidas_por_pista[pista] = caidas_por_pista.get(pista, 0) + 1
                        if caidas_por_pista[pista] >= 2 and pista not in self.pistas_excluidas:
                            self.pistas_excluidas.append(pista)
                            self.log(
                                f"{datetime.now().strftime(DATE_FORMAT)}: La pista {pista} ha "
                                f"cerrado el juego 2 veces: se excluye en este entrenamiento. "
                                f"Para excluirla siempre, añádela a pistas_excluidas en "
                                f"hyperparameters.yml"
                            )
                    if caidas_seguidas > MAX_CAIDAS_SEGUIDAS:
                        raise RuntimeError(
                            "El juego se ha cerrado demasiadas veces seguidas. Prueba sin "
                            "--render o revisa el controlador de la tarjeta gráfica."
                        ) from error
                    cerrar_seguro(env)
                    time.sleep(3)
                    env = recrear_env()
                    continue  # el episodio a medias no cuenta
                caidas_seguidas = 0

                rewards_per_episode.append(episode_reward)

                if is_training:
                    # Guardar el mejor modelo (vídeo 8, fase 1)
                    n = self.media_mejor_modelo
                    if n == 1:
                        valor = episode_reward
                    elif len(rewards_per_episode) >= n:
                        valor = float(np.mean(rewards_per_episode[-n:]))
                    else:
                        valor = -float("inf")  # aún no hay N episodios para la media
                    if valor > best_reward:
                        que = "recompensa" if n == 1 else f"media de {n} episodios"
                        self.log(
                            f"{datetime.now().strftime(DATE_FORMAT)}: Nueva mejor {que} "
                            f"{valor:0.1f} en el episodio {episode}, guardando modelo..."
                        )
                        torch.save(policy_dqn.state_dict(), self.MODEL_FILE)
                        if self.env_id.startswith("supertuxkart/"):
                            torch.save(
                                {
                                    "state_dict": policy_dqn.state_dict(),
                                    # tamaños y arquitectura, como enteros de Python
                                    # (torch.load con weights_only=True rechaza numpy)
                                    **policy_dqn.arquitectura(),
                                },
                                ACTOR_FILE,
                            )
                        best_reward = valor

                    # Reducir épsilon al final de cada episodio (vídeos 4-5, fase 2)
                    epsilon = max(epsilon * self.epsilon_decay, self.epsilon_min)
                    epsilon_history.append(epsilon)

                    # Punto de guardado para poder continuar (--continuar)
                    self.guardar_checkpoint(
                        policy_dqn,
                        target_dqn,
                        {
                            "perfil": self.hyperparameter_set,
                            "epsilon": float(epsilon),
                            "best_reward": float(best_reward),
                            "step_count": int(step_count),
                            "episode": int(episode),
                            "rewards_per_episode": [float(r) for r in rewards_per_episode],
                            "epsilon_history": [float(e) for e in epsilon_history],
                        },
                    )

                    # Actualizar el gráfico cada 10 segundos
                    current_time = datetime.now()
                    if current_time - last_graph_update_time > timedelta(seconds=10):
                        self.save_graph(rewards_per_episode, epsilon_history)
                        last_graph_update_time = current_time

                    extra = ""
                    if isinstance(info, dict) and info.get("pista"):
                        extra += f" | pista {info['pista']}"
                    if isinstance(info, dict) and "position" in info:
                        extra += f" | posición {info['position']}"
                        if info.get("atascado"):
                            extra += " | atascado"
                        if info.get("contrario"):
                            extra += " | dirección contraria"
                        if self.recompensa_params:
                            extra += f" | recompensa del repo {recompensa_repo:0.1f}"
                    objetos = info.get("objetos") if isinstance(info, dict) else None
                    usa_objetos = any(
                        self.recompensa_params.get(k)
                        for k in ("premio_nitro", "premio_caja", "castigo_platano")
                    )
                    if objetos and usa_objetos:
                        extra += (
                            f" | plátanos {objetos['platanos']} nitros {objetos['nitros']}"
                            f" cajas {objetos['cajas']}"
                        )
                        historial_objetos.append(objetos)
                    print(
                        f"Episodio {episode}: recompensa {episode_reward:0.1f} | "
                        f"épsilon {epsilon:0.3f} | pasos totales {step_count}{extra}"
                    )
                    # Cada 50 episodios: media de objetos, para ver si aprende a
                    # esquivar plátanos y recoger nitro y cajas
                    if historial_objetos and len(historial_objetos) % 50 == 0:
                        ultimos = historial_objetos[-50:]
                        medias = {
                            k: np.mean([o[k] for o in ultimos])
                            for k in ("platanos", "nitros", "cajas")
                        }
                        self.log(
                            f"{datetime.now().strftime(DATE_FORMAT)}: Media de los últimos 50 "
                            f"episodios: plátanos {medias['platanos']:.2f} | nitros "
                            f"{medias['nitros']:.2f} | cajas {medias['cajas']:.2f}"
                        )
                else:
                    pista = info.get("pista") if isinstance(info, dict) else None
                    print(
                        f"Episodio {episode}: recompensa {episode_reward:0.1f}"
                        + (f" | pista {pista}" if pista else "")
                    )
        finally:
            # Importante en SuperTuxKart: cierra el proceso del juego
            cerrar_seguro(env)

    def save_graph(self, rewards_per_episode, epsilon_history):
        """Gráfico de recompensa (cada episodio y media de 100) y de épsilon."""
        recompensas = np.asarray(rewards_per_episode, dtype=float)
        episodios = np.arange(len(recompensas))

        # Media de los últimos 100 episodios (vectorizada con suma acumulada)
        acumulada = np.cumsum(np.insert(recompensas, 0, 0.0))
        inicio = np.maximum(0, episodios - 99)
        media = (acumulada[episodios + 1] - acumulada[inicio]) / (episodios + 1 - inicio)

        fig, (ax1, ax2) = plt.subplots(
            1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [3, 1]}
        )
        ax1.plot(episodios, recompensas, color="#9bb7d4", lw=0.5, alpha=0.7, label="Episodio")
        ax1.plot(episodios, media, color="#1f4e79", lw=2, label="Media de 100 episodios")
        ax1.set_title(f"Recompensa ({self.hyperparameter_set})")
        ax1.set_xlabel("Episodio")
        ax1.grid(alpha=0.3)
        ax1.legend(loc="lower right", frameon=False)

        ax2.plot(np.arange(len(epsilon_history)), epsilon_history, color="#c0504d")
        ax2.set_title("Épsilon")
        ax2.set_xlabel("Episodio")
        ax2.set_ylim(0, 1.05)
        ax2.grid(alpha=0.3)

        fig.tight_layout()
        fig.savefig(self.GRAPH_FILE)
        plt.close(fig)

    # Optimización por lotes (vídeos 6-7)
    def optimize(self, mini_batch, policy_dqn, target_dqn):
        # Fase 4: desempaquetar y apilar el lote
        states, actions, new_states, rewards, terminations = zip(*mini_batch)

        states = torch.stack(states)
        actions = torch.stack(actions)
        new_states = torch.stack(new_states)
        rewards = torch.stack(rewards)
        terminations = torch.tensor(terminations).float().to(device)

        # Fase 5: Q objetivo de todo el lote a la vez
        with torch.no_grad():
            if self.double_dqn:
                # Double DQN: la red de política ELIGE la mejor acción del estado
                # siguiente y la red objetivo la VALORA. Evita que la DQN sobreestime
                # los valores Q al elegir y valorar con la misma red.
                mejores = policy_dqn(new_states).argmax(dim=1)
                q_siguiente = (
                    target_dqn(new_states).gather(dim=1, index=mejores.unsqueeze(dim=1)).squeeze(dim=1)
                )
            else:
                q_siguiente = target_dqn(new_states).max(dim=1)[0]
            target_q = rewards + (1 - terminations) * self.discount_factor_g * q_siguiente

        # Fase 6: Q actual de la acción tomada en cada experiencia
        current_q = policy_dqn(states).gather(dim=1, index=actions.unsqueeze(dim=1)).squeeze(dim=1)

        loss = self.loss_fn(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()  # Fase 2: retropropagación
        # Recorte de gradiente: estabiliza con las recompensas grandes de SuperTuxKart
        torch.nn.utils.clip_grad_norm_(policy_dqn.parameters(), self.max_grad_norm)
        self.optimizer.step()  # Fase 3: actualizar pesos


if __name__ == "__main__":
    # El bloque __main__ es obligatorio con pystk2 (lanza el juego en un subproceso)
    parser = argparse.ArgumentParser(description="Entrenar o probar el agente DQN.")
    parser.add_argument("hyperparameters", help="Nombre del perfil en hyperparameters.yml")
    parser.add_argument("--train", help="Modo entrenamiento", action="store_true")
    parser.add_argument(
        "--render", help="Mostrar ventana también al entrenar (más lento)", action="store_true"
    )
    parser.add_argument(
        "--continuar",
        nargs="?",
        const="auto",
        default=None,
        metavar="RUTA",
        help="Continuar el entrenamiento. Sin RUTA usa el último punto guardado "
        "(runs/<perfil>_checkpoint.pt o runs/<perfil>.pt)",
    )
    parser.add_argument(
        "--epsilon", type=float, default=None, help="Épsilon inicial al continuar (0 a 1)"
    )
    parser.add_argument(
        "--epsilon-min",
        type=float,
        default=None,
        help="Sustituye el epsilon_min del YAML (0 = sin acciones al azar al final)",
    )
    parser.add_argument(
        "--modelo",
        default=None,
        metavar="RUTA",
        help="Solo en modo prueba: archivo de pesos a cargar (por defecto runs/<perfil>.pt)",
    )
    args = parser.parse_args()

    # Evitar que las opciones se ignoren sin avisar
    if not args.train and (
        args.continuar or args.epsilon is not None or args.epsilon_min is not None
    ):
        parser.error("--continuar, --epsilon y --epsilon-min solo sirven para entrenar: añade --train")
    for nombre, valor in (("--epsilon", args.epsilon), ("--epsilon-min", args.epsilon_min)):
        if valor is not None and not 0.0 <= valor <= 1.0:
            parser.error(f"{nombre} debe estar entre 0 y 1")
    if args.train and args.modelo:
        parser.error("--modelo es para el modo prueba; para entrenar desde un archivo usa --continuar RUTA")

    dql = Agent(hyperparameter_set=args.hyperparameters)
    if args.epsilon_min is not None:
        dql.epsilon_min = args.epsilon_min
    if args.epsilon is not None and args.epsilon < dql.epsilon_min:
        print(
            f"Aviso: --epsilon {args.epsilon} es menor que epsilon_min {dql.epsilon_min}; "
            f"tras el primer episodio subirá a {dql.epsilon_min}. Usa también --epsilon-min."
        )

    try:
        if args.train:
            dql.run(
                is_training=True,
                render=args.render,
                continuar=args.continuar,
                epsilon_inicial=args.epsilon,
            )
        else:
            dql.run(is_training=False, render=True, modelo=args.modelo)
    except KeyboardInterrupt:
        print("\nDetenido con Ctrl+C. El mejor modelo está en", dql.MODEL_FILE)
        if args.train:
            print("Para seguir más tarde: python agent.py", args.hyperparameters, "--train --continuar")
