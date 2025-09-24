import jax
import jax.numpy as jnp
import yaml
import pickle
import cloudpickle
from datetime import datetime
import os
import matplotlib.pyplot as plt
import json
import optax
from typing import NamedTuple

class Transition(NamedTuple):
    done: jnp.ndarray
    action: jnp.ndarray
    value: jnp.ndarray
    reward: jnp.ndarray
    log_prob: jnp.ndarray
    obs: jnp.ndarray
    info: jnp.ndarray

def load_config_dict(file_path: str) -> dict:
    import importlib.util
    spec = importlib.util.spec_from_file_location("config", file_path)
    config_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(config_module)
    return config_module.config

def load_config(file_path):
    with open(file_path, 'r') as file:
        config = yaml.safe_load(file)
    return config

def save_config(config, env_dir):
    config_path = os.path.join(env_dir, f"config.json")
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=4)
    print(f"Config saved to {config_path}")

def save_results(data, config, env_name, env_dir):
    # Create a subdirectory for the environment within the main run directory
    os.makedirs(env_dir, exist_ok=True)

    # Save the pickle file
    pickle_path = os.path.join(env_dir, "out.pkl")
    with open(pickle_path, 'wb') as f:
        cloudpickle.dump(data, f)
    print(f"Results saved to {pickle_path}")
        
    save_config(config, env_dir)
    print(f"Config saved to {os.path.join(env_dir, f'config.json')}")

    return env_dir

def save_plot(env_dir, env_name, steps_per_pi, episodic_return):
    plt.figure()
    plt.plot([i * steps_per_pi for i in range(len(episodic_return))], episodic_return, 'o-')
    plt.xlabel("Step")
    plt.ylabel("Return")
    plt.title(env_name)
    plt.legend()

    # Save plot as a .png file in the environment directory
    plot_path = os.path.join(env_dir, f"plot.png")
    plt.savefig(plot_path)
    plt.close()
    print(f"Plot saved to {plot_path}")
    return env_dir

def get_lr(config, total_grad_steps):
    if config['LR_SCHEDULE'] == 'linear':
        lr = optax.linear_schedule( # decays during FQE
            init_value=config["LR"],
            end_value=config.get('LR_END', 1e-15),
            transition_steps= total_grad_steps
        )
    elif config['LR_SCHEDULE'] == 'cosine':
        lr = optax.warmup_cosine_decay_schedule( # decays during FQE
            init_value=1e-20,
            peak_value = config["LR"], 
            warmup_steps = total_grad_steps // 20,
            end_value=config.get('LR_END', 1e-20),
            decay_steps = total_grad_steps
        )
    elif config['LR_SCHEDULE'] == 'warm_restarts': #This learning rate schedule applies multiple joined cosine decay cycles.
        def construct_sgdr_phases(config, total_grad_steps, num_phases=10):
            peak_lrs = np.linspace(config["LR"], config.get('LR_END', 1e-20), num_phases)  # Peaks decay linearly
            start_lrs = np.concatenate((peak_lrs[2:], [config.get('LR_END', 1e-20)] * 2))  # Start at peak after next
            decay_steps = total_grad_steps // num_phases
            cosine_kwargs = [
                {
                    'init_value': start,  # Starts at the peak after next
                    'peak_value': peak,   # Warms up to the current phase's peak
                    'warmup_steps': min(1, decay_steps // 10),
                    'end_value': end,     # Decays to the next peak
                    'decay_steps': decay_steps
                }
                for start, peak, end in zip(start_lrs, peak_lrs, jnp.roll(peak_lrs, -1))
            ]
            return optax.sgdr_schedule(cosine_kwargs)
        lr = construct_sgdr_phases(config, total_grad_steps)
    else:
        lr = config['LR']
    return lr

def shuffle_and_batch(rng, transitions, n_minibatches):
    def preprocess_transition(x, rng):
        x = x.reshape(-1, *x.shape[2:])  # num_steps*num_envs (batch_size), ...
        x = jax.random.permutation(rng, x)  # shuffle the transitions
        x = x.reshape(n_minibatches, -1, *x.shape[1:])  # num_mini_updates, batch_size/num_mini_updates, ...
        return x
    minibatches = jax.tree.map(lambda x: preprocess_transition(x, rng), transitions)  # num_actors*num_envs (batch_size), ...
    return minibatches