import os
import json
import cloudpickle
import sys
sys.path.append(os.path.abspath(".."))
import os
os.environ["JAX_PLATFORMS"] = "cpu"

import jax
print(jax.devices())  # Should list CPU devices only

import matplotlib.pyplot as plt
import numpy as np
import jax.numpy as jnp
# from networks import *
from scipy.stats import sem  # For standard error of the mean

def load_run_data(run_folder_name, env_name, results_base_path="../results"):
    """
    Load the configuration and output data for a run given the run folder and environment.
    
    Parameters:
    - run_folder_name (str): The timestamped run folder name, e.g., "dpi_20241110_193658"
    - env_name (str): The environment name, e.g., "Asterix-MinAtar"
    - results_base_path (str): Base path to the results directory, default is a sibling "results" directory.
    
    Returns:
    - config (dict): Loaded JSON configuration.
    - results (object): Loaded output data from pickle.
    """
    # Construct paths
    run_path = os.path.join(results_base_path, run_folder_name, env_name)
    config_path = os.path.join(run_path, "config.json")
    results_path = os.path.join(run_path, "out.pkl")
    
    # Load the config
    with open(config_path, 'r') as json_file:
        config = json.load(json_file)
    
    # Load the results
    with open(results_path, 'rb') as pkl_file:
        results = cloudpickle.load(pkl_file)
    return config, results


def smooth_data(data, window_size=5):
    """Applies a simple moving average while preserving shape and avoiding edge effects."""
    if window_size <= 1:
        return data

    pad_size = (window_size - 1) // 2
    padded_data = np.pad(data, (pad_size, pad_size), mode='edge')  
    smoothed = np.convolve(padded_data, np.ones(window_size) / window_size, mode='same')

    return smoothed[: len(data)]  # Trim to match original length


def plot_experiments(envs, experiments, key = 'test_returned_episode_returns', show_sem = True, remove_first_points=1):
    """
    Plots experimental results for multiple environments in a grid.
    
    Parameters:
    - envs (list of str): List of environment names.
    - experiments (list of dicts): List of base experiment configurations.
    """
    # fig, axes = plt.subplots(2, 2, figsize=(12, 10), sharex=True, constrained_layout=True)
    fig, axes = plt.subplots(2, int(np.ceil(len(envs)/2)), figsize=(14,6))

    axes = axes.flatten()  # Flatten for easy iteration
    custom_handles = []
    custom_labels = []
    for i, ax, env in zip(range(len(envs)), axes, envs):
        
        # Initialize variables to track min and max returns for scaling
        env_min_return = float('inf')
        env_max_return = -float('inf')
        
        # Plot each experiment
        for exp in experiments:
            key = exp.get('key', key)
            config, metrics = load_run_data(exp['run_dir'], env)
            env_steps_per_step = config['NUM_STEPS'] * config['NUM_ENVS']
            if 'metrics' in metrics.keys():
                metrics = metrics['metrics']
            label = exp['label']
            color = exp.get('color', 'black')
            show_markers = exp.get('show_policy_markers', False)
            smoothing = exp.get('smoothing', 1)  # Default: No smoothing
            marker = exp.get('marker', 'o')

            # Extract data
            # global_idx = metrics['global_idx'][0]  # Assume same x-axis across seeds
            try:
                global_idx = [env_steps_per_step * i for i in range(len(metrics[key][0]))]
            except: 
                global_idx = [env_steps_per_step * i for i in range(len(metrics[key]))]
            
            test_returns = metrics[key]  # Shape: (num_seeds, total_steps), or possibly (num_seeds, total_steps, NUM_ENVS, NUM_STEPS)
            if len(test_returns.shape) == 4:
                test_returns = metrics[key].mean(-1).mean(-1)  # Shape: (num_seeds, total_steps)

            # Compute statistics
            mean_return = test_returns.mean(axis=0)
            sem_return = sem(test_returns, axis=0)
            if env in ('reacher', 'pusher'):
                remove_first_points = 100
            if remove_first_points > 0:
                global_idx = global_idx[remove_first_points:]
                mean_return = mean_return[remove_first_points:]
                sem_return = sem_return[remove_first_points:]
            
            marker_indices = [int(i * (len(global_idx)-1) / 9) for i in range(10)]

            # Update min and max return values for scaling
            env_min_return = min(env_min_return, mean_return.min())
            env_max_return = max(env_max_return, mean_return.max())

            # Apply smoothing if enabled
            mean_return = smooth_data(mean_return, smoothing)
            sem_return = smooth_data(sem_return, smoothing)

            # Plot mean return
            if i > 0:
                ax.plot(global_idx, mean_return, color=color)
            if i == 0:
                ax.plot(global_idx, mean_return, label=label, color=color)
            
            ax.plot([global_idx[i] for i in marker_indices], 
                    [mean_return[i] for i in marker_indices], 
                    color=color, marker=marker, linestyle='', ms=6)
            
            # Add to custom legend handles (do this only once for the first environment)
            if env == envs[0]:
                # Create a custom handle that shows both line and marker
                custom_line = plt.Line2D([0], [0], color=color, marker=marker,)
                custom_handles.append(custom_line)
                custom_labels.append(label)

            # Add shaded confidence interval (95% CI)
            if show_sem:
                ax.fill_between(global_idx, mean_return - sem_return, mean_return + sem_return, alpha=0.2, color=color)

            # Add policy change markers
            if show_markers:
                pi_idx = metrics['pi_idx'][0]  # Assume first seed for markers
                change_points = np.where(np.diff(pi_idx) != 0)[0] + 1
                for cp in change_points:
                    ax.axvline(global_idx[cp], color='k', linestyle='dashed', alpha=0.5)
            
            print(f"{env} | {exp['label']} | mean_ret {mean_return.mean():.2f}, max_ret = {mean_return.max():.2f}")

        # Set individual y-axis limits for each environment
        ax.set_ylim(env_min_return - 0.1 * (env_max_return - env_min_return), 
                    env_max_return + 0.1 * (env_max_return - env_min_return))

        # Formatting
        ax.set_title(env, fontsize=12, fontweight="bold")
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.7)
        
        

    # Global formatting
    # fig.supxlabel("Environment Step", fontsize=10, y=-.025)
    # fig.supylabel("Episode Return", fontsize=10, x=-0.1)
    # fig.suptitle("Training Curves", fontsize=16, fontweight="bold")

    # Add a shared legend in the last subplot
    # axes[0].legend(loc="upper left")
    fig.legend(custom_handles, custom_labels, loc = 'lower left', ncol=len(custom_labels), 
               fontsize=12, frameon=True)
    # fig.legend(loc = 'lower left', ncol=len(envs), )

    plt.tight_layout()
    plt.show()
    return fig

def plot_metric_with_pi(ax, metrics, idx, metric='q_loss', title=None, log_scale=False, color='blue', label=None, show_policy_markers=True, line_alpha=1.0, smoothing=1):
    """ Plots a specified metric with optional policy change markers in a given subplot. """
    # global_idx = metrics['global_idx']
    metric_values = metrics[metric]
    print(metric_values.shape)
    if len(metric_values.shape) > 2:
        print('taking the mean on two axes')
        metric_values = metric_values.mean(-1).mean(-1)

    # Extract the data for the selected run
    x_values = [i for i in range(len(metrics[metric][idx]))]
    y_values = metric_values[idx]
    y_values = smooth_data(y_values, smoothing)

    # Plot the selected run
    ax.plot(x_values, y_values, label=label, color=color, alpha=line_alpha)

    # Policy change markers
    if show_policy_markers:
        pi_idx = metrics['pi_idx']
        change_points = np.where(np.diff(pi_idx[idx]) != 0)[0] + 1
        for cp in change_points:
            ax.axvline(x_values[cp], color='k', linestyle='dashed', alpha=0.5)

    ax.set_title(title, fontsize=12)
    if log_scale:
        ax.set_yscale('log')
    ax.grid(True, linestyle='--', linewidth=0.5, alpha=0.7)

def plot_representative_runs(env_name, experiments, metric, log_scale=False, line_alpha=1,smoothing=1.0):
    # Create subplots with shared x and y axes
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharex=True, sharey=True, constrained_layout=True)

    axes[0].set_ylabel(metric, fontsize=12)  # Set y-axis label only for first subplot
    axes[1].set_xlabel('Global FQE Round', fontsize=12)  # Set x-axis label only for the middle subplot

    # Plot each selected run for each experiment
    for ax, run_type in zip(axes, ["Best Run", "Median Run", "Worst Run"]):
        for exp in experiments:
            idx = exp["selected_runs"][run_type]  # Get the selected run index
            plot_metric_with_pi(ax, exp["metrics"], idx, 
                                metric=metric,
                                title=run_type, 
                                color=exp["color"], 
                                label=exp["label"],
                                show_policy_markers=exp["show_policy_markers"],
                                log_scale=log_scale,
                                line_alpha = line_alpha,
                                smoothing = smoothing)

    # Add a legend in the last subplot
    axes[-1].legend(loc="upper right")

    plt.suptitle(f"{env_name} {metric} Across Best, Median, and Worst Runs for Different Experiments", fontsize=14, fontweight='bold')
    plt.show()

def add_selected_runs(experiment_dict, key = 'test_returned_episode_returns'):
    """
    Identify the best, worst, and median runs from a single experiment dictionary
    containing a 'metrics' field.
    
    Parameters:
    - experiment_dict (dict): A dictionary containing the experiment details and 'metrics' field.
    
    Returns:
    - selected_runs (dict): A dictionary containing the best, median, and worst run indices.
    """
    
    metrics = experiment_dict['metrics']  # Access the 'metrics' field from the experiment dictionary
    
    if 'ppo' in experiment_dict['run_dir']:
        mean_test_returns = metrics[key].mean(-1).mean(-1)  # Shape: (num_seeds, num_steps)
        best = jnp.argmax(mean_test_returns.max(axis=0))
        worst = jnp.argmin(mean_test_returns.max(axis=0))
        median_idx = jnp.argsort(mean_test_returns, axis=0)[len(mean_test_returns) // 2]  # Get median index
    else:
        mean_test_returns = metrics[key]  # Shape: (num_seeds, num_steps)
        best = jnp.argmax(mean_test_returns.max(axis=1), axis=0)
        worst = jnp.argmin(mean_test_returns.max(axis=1), axis=0)
        median_idx = jnp.argsort(mean_test_returns,axis=1)[len(mean_test_returns) // 2]  # Get median index

    best = jnp.argmax(mean_test_returns.max(axis=1))
    worst = jnp.argmin(mean_test_returns.max(axis=1))
    median_idx = jnp.argsort(mean_test_returns.max(axis=1),axis=0)[len(mean_test_returns) // 2]  # Get median index
    selected_runs = {'Best Run': best, 'Median Run': median_idx, 'Worst Run': worst}
    return selected_runs