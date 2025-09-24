import jax
import jax.numpy as jnp
import numpy as np
from flax.training.train_state import TrainState
import optax
# from utils import batch_evaluate
from utils import get_lr, Transition
from wrappers import (  BraxGymnaxWrapper, 
                        ClipAction, 
                        VecEnv, 
                        NormalizeVecObservation, 
                        NormalizeVecReward
)
from gymnax.wrappers.purerl import LogWrapper
import wandb
from network import ActorCritic

def prospect_theory_transform(z, alpha=0.88, lambd=2.25, z0=0):
  """
  Calculates the value of an real valued outcome based on Prospect Theory.

  Args:
    z: The outcome or gain/loss signal (e.g., the advantage).
    alpha: The exponent for diminishing sensitivity (typically < 1).
    lambd: The loss aversion coefficient (typically > 1).
    z0: The reference point to distinguish gains from losses.

  Returns:
    The subjective value of the outcome.
  """
  is_gain = (z >= z0)
  gain_value = (z - z0)**alpha
  loss_value = -lambd * (z0 - z)**alpha
  return jnp.where(is_gain, gain_value, loss_value)

def standardize_no_sign_flip(x):
    standardized_x = (x - jnp.mean(x)) / (x.std() + 1e-8)
    
    min_val = jnp.min(jnp.abs(standardized_x))
    
    sign_flipped = jnp.sign(x) * jnp.sign(standardized_x) < 0
    
    min_vals = jnp.sign(x) * min_val

    return jnp.where(sign_flipped, min_vals, standardized_x)

def center_preserve_sign(x):
    centered_x = x - jnp.mean(x)
    pos = centered_x > 0
    neg = centered_x < 0
    fallback = 1e-8
    
    # Find min positive and max negative values
    min_positive = jnp.where( # positive value closest to zero after centering
        jnp.any(pos),
        jnp.min(jnp.where(pos, centered_x, jnp.inf)),
        fallback
    )
    max_negative = jnp.where( # negative val closest to zero after centering
        jnp.any(neg),
        jnp.max(jnp.where(neg, centered_x, -jnp.inf)),
        -fallback
    )
    
    # Identify values that changed sign after centering
    sign_flipped = jnp.sign(x) * jnp.sign(centered_x) < 0
    
    # Separate handling for positive and negative flipped values
    pos_flipped_abs = jnp.where(jnp.logical_and(sign_flipped, x > 0), jnp.abs(x), 0.0)
    neg_flipped_abs = jnp.where(jnp.logical_and(sign_flipped, x < 0), jnp.abs(x), 0.0)
    
    scaling_factor = jnp.clip(jnp.std(x) / (jnp.max(jnp.abs(x)) + 1e-8), 0.01, 1.0)

    # Get maximum magnitudes of flipped values
    largest_flipped_pos = jnp.maximum(jnp.max(pos_flipped_abs), fallback)
    largest_flipped_neg = jnp.maximum(jnp.max(neg_flipped_abs), fallback)  
    
    # Calculate replacement values
    replacement_values = jnp.where(
        x > 0,
        (x / largest_flipped_pos) * min_positive * scaling_factor, # the largest flipped x will be set to min_positive * scaling factor. All others flipped x's will be smaller.
        (jnp.abs(x) / largest_flipped_neg) * max_negative * scaling_factor 
    )
    
    return jnp.where(sign_flipped, replacement_values, centered_x)

# PPO
def make_train(config):
    
    batch_size = config["NUM_STEPS"] * config["NUM_ENVS"] 
    config["MAX_NUM_POLICIES"] = config["TOTAL_TIMESTEPS"] // batch_size
    config["NUM_EPOCHS"], config['MINIBATCH_SIZE'] = config["NETWORK_CONFIG"]["NUM_EPOCHS"], config["NETWORK_CONFIG"]['MINIBATCH_SIZE']
    config["NUM_MINIBATCHES"] = batch_size // config["MINIBATCH_SIZE"] 
    config["NUM_UPDATES"] = config["TOTAL_TIMESTEPS"] // batch_size
    total_grad_steps = config["MAX_NUM_POLICIES"] * config["NUM_MINIBATCHES"] * config["NUM_EPOCHS"]
    
    env, env_params = BraxGymnaxWrapper(config["ENV_NAME"]), None
    env = LogWrapper(env)
    env = ClipAction(env)
    env = VecEnv(env)
    if config["NETWORK_CONFIG"]["NORMALIZE_ENV"]:
        env = NormalizeVecObservation(env)
        env = NormalizeVecReward(env, config["GAMMA"])

    if config["STANDARDIZE_GAE"] == 'minibatch':
        def standardize_gae(g): return (g - g.mean())/ (g.std() + 1e-8)
        def pre_process_adv(a): return a
    elif config["STANDARDIZE_GAE"] == 'minibatch_no_flip':
        def standardize_gae(g): return standardize_no_sign_flip(g)
        def pre_process_adv(a): return a
    elif config["STANDARDIZE_GAE"] == 'batch_no_flip': 
        def standardize_gae(g): return g
        def pre_process_adv(a): return center_preserve_sign(a)
    elif config["STANDARDIZE_GAE"] == 'both_no_flip': 
        def standardize_gae(g): return standardize_no_sign_flip(g)
        def pre_process_adv(a): return center_preserve_sign(a)

    def train(rng):

        network = ActorCritic(env.action_space(env_params).shape[0], activation=config["NETWORK_CONFIG"]["ACTIVATION"])
        rng, _rng = jax.random.split(rng)
        init_x = jnp.zeros(env.observation_space(env_params).shape)
        network_params = network.init(_rng, init_x)
        
        lr = get_lr(config["NETWORK_CONFIG"], total_grad_steps)
        
        tx = optax.chain(
                optax.clip_by_global_norm(config["NETWORK_CONFIG"]["MAX_GRAD_NORM"]),
                optax.adamw(learning_rate=lr, eps=1e-5),
        )
        train_state = TrainState.create(
            apply_fn=network.apply,
            params=network_params,
            tx=tx,
        )

        # INIT ENV
        rng, _rng = jax.random.split(rng)
        reset_rng = jax.random.split(_rng, config["NUM_ENVS"])
        obsv, env_state = env.reset(reset_rng, env_params)
        
        # TRAIN LOOP
        def _update_step(runner_state, unused):
            # COLLECT TRAJECTORIES
            def _env_step(runner_state, unused):
                train_state, env_state, last_obs, rng, idx = runner_state

                # SELECT ACTION
                rng, _rng = jax.random.split(rng)
                pi, value = network.apply(train_state.params, last_obs)
                action = pi.sample(seed=_rng)
                log_prob = pi.log_prob(action)

                # STEP ENV
                rng, _rng = jax.random.split(rng)
                rng_step = jax.random.split(_rng, config["NUM_ENVS"])
                obsv, env_state, reward, done, info = env.step(rng_step, env_state, action, env_params)
                transition = Transition(
                    done, action, value, reward, log_prob, last_obs, info
                )
                runner_state = (train_state, env_state, obsv, rng, idx)
                return runner_state, transition
            # end env_step

            runner_state, traj_batch = jax.lax.scan(
                _env_step, runner_state, None, config["NUM_STEPS"]
            )
            train_state, env_state, last_obs, rng, idx = runner_state
            
            # CALCULATE ADVANTAGE
            _, last_val = network.apply(train_state.params, last_obs)

            def _calculate_gae(traj_batch, last_val):
                def _get_advantages(gae_and_next_value, transition):
                    gae, next_value = gae_and_next_value
                    done, value, reward = (
                        transition.done,
                        transition.value,
                        transition.reward,
                    )
                    delta = reward + config["GAMMA"] * next_value * (1 - done) - value
                    gae = (
                        delta
                        + config["GAMMA"] * config["GAE_LAMBDA"] * (1 - done) * gae
                    )
                    return (gae, value), gae

                _, advantages = jax.lax.scan(
                    _get_advantages,
                    (jnp.zeros_like(last_val), last_val),
                    traj_batch,
                    reverse=True,
                    unroll=16,
                )
                return advantages, advantages + traj_batch.value

            advantages, targets = _calculate_gae(traj_batch, last_val)

            # UPDATE NETWORK
            def _update_epoch(update_state, unused):
                def _update_minbatch(train_state, batch_info):
                    traj_batch, advantages, targets = batch_info

                    def _loss_fn(params, traj_batch, gae, targets):
                        # RERUN NETWORK
                        pi, value = network.apply(params, traj_batch.obs)
                        log_prob = pi.log_prob(traj_batch.action)

                        # CALCULATE VALUE LOSS
                        value_pred_clipped = traj_batch.value + (
                            value - traj_batch.value
                        ).clip(-config["CLIP_EPS"], config["CLIP_EPS"])
                        value_losses = jnp.square(value - targets)
                        value_losses_clipped = jnp.square(value_pred_clipped - targets)
                        value_loss = (
                            0.5 * jnp.maximum(value_losses, value_losses_clipped).mean()
                        )

                        # CALCULATE ACTOR LOSS
                        ratio = jnp.exp(log_prob - traj_batch.log_prob)
                        gae = standardize_gae(gae)
                        loss_actor1 = ratio * gae
                        loss_actor2 = (
                            jnp.clip(
                                ratio,
                                1.0 - config["CLIP_EPS"],
                                1.0 + config["CLIP_EPS"],
                            )
                            * gae
                        )
                        loss_actor = -jnp.minimum(loss_actor1, loss_actor2)
                        loss_actor = loss_actor.mean()
                        entropy = pi.entropy().mean()

                        total_loss = (
                            loss_actor
                            + config["NETWORK_CONFIG"]["VF_COEF"] * value_loss
                            - config["ENT_COEF"] * entropy
                        )
                        return total_loss, (value_loss, loss_actor, entropy)

                    grad_fn = jax.value_and_grad(_loss_fn, has_aux=True)
                    total_loss, grads = grad_fn(
                        train_state.params, traj_batch, advantages, targets
                    )
                    train_state = train_state.apply_gradients(grads=grads)
                    return train_state, total_loss

                train_state, traj_batch, advantages, targets, rng = update_state
                rng, _rng = jax.random.split(rng)
                batch_size = config["MINIBATCH_SIZE"] * config["NUM_MINIBATCHES"]
                assert (
                    batch_size == config["NUM_STEPS"] * config["NUM_ENVS"]
                ), "batch size must be equal to number of steps * number of envs"
                permutation = jax.random.permutation(_rng, batch_size)
                batch = (traj_batch, advantages, targets)
                batch = jax.tree_util.tree_map(
                    lambda x: x.reshape((batch_size,) + x.shape[2:]), batch
                )
                shuffled_batch = jax.tree_util.tree_map(
                    lambda x: jnp.take(x, permutation, axis=0), batch
                )
                minibatches = jax.tree_util.tree_map(
                    lambda x: jnp.reshape(
                        x, [config["NUM_MINIBATCHES"], -1] + list(x.shape[1:])
                    ),
                    shuffled_batch,
                )
                train_state, total_loss = jax.lax.scan(
                    _update_minbatch, train_state, minibatches
                )
                update_state = (train_state, traj_batch, advantages, targets, rng)
                return update_state, total_loss
            
            prospect_advantages = prospect_theory_transform(advantages)
            
            update_state = (train_state, traj_batch, prospect_advantages, targets, rng)
            update_state, loss_info = jax.lax.scan(
                _update_epoch, update_state, None, config["NUM_EPOCHS"]
            )
            train_state, _, _, _, rng = update_state
            mean_adv = advantages.mean()    
            mean_prospect_adv = prospect_advantages.mean()

            metric = {  "pi_idx": idx,
                        "pi_num": idx,
                        "advantage": mean_adv,
                        "pr_advantage": mean_prospect_adv,
            }
            metric.update({k: v.mean() for k, v in traj_batch.info.items()}) # performance
            
            # jax.debug.print("IDX {i} | Mean Return {m:.2f}", i = idx, m = jnp.mean(metric['returned_episode_returns']))
            runner_state = (train_state, env_state, last_obs, rng, idx+1)
            return runner_state, metric

        rng, _rng = jax.random.split(rng)
        runner_state = (train_state, env_state, obsv, _rng, 0)
        runner_state, metrics = jax.lax.scan(
            _update_step, runner_state, None, config["NUM_UPDATES"]
        )
        return {"runner_state": runner_state, "metrics": metrics}

    return train

def tune(in_config, env_name):
    import copy
    import wandb
    """Hyperparameter sweep with wandb."""
    alg_name = "PrPO"
    project_name = f"{alg_name}_hyperparam_tuning"
    
    def wrapped_make_train():
        wandb.init(project=project_name)

        config = copy.deepcopy(in_config)
        for k, v in dict(wandb.config).items():
            config[k] = v

        print("running experiment with params:", config)

        rng = jax.random.PRNGKey(config["SEED"])
        rngs = jax.random.split(rng, config["NUM_SEEDS"])
        train_vjit = jax.jit(jax.vmap(make_train(config)))
        outs = jax.block_until_ready(train_vjit(rngs))
        metrics = outs['metrics']
        metrics['mean_test_return'] = jnp.mean(metrics['returned_episode_returns'])
        metrics['max_test_return'] = jnp.max(metrics['returned_episode_returns'].mean(-1))
        # wandb.log(metrics)
        wandb.log({
            'mean_test_return': metrics['mean_test_return'],
            'max_test_return': metrics['max_test_return'],}
        )
        # end wrapped_make_train

    sweep_config = {
        "name": f"{alg_name}_{env_name}",
        "method": "grid",
        "metric": {
            "name": "max_test_return",
            "goal": "maximize",
        },
        'parameters': {
            "LR": {'values': [2.5e-3 , 5e-4, 1e-4] },
        },
    }

    sweep_id = wandb.sweep(sweep_config, project=project_name)
    wandb.agent(sweep_id, wrapped_make_train, count=1000)
    # end tune

def train_and_evaluate_seeds(config, env_name, rng, run_dir, num_seeds):
    """Train and evaluate the model for a single environment."""
    config['ENV_NAME'] = env_name
    steps_per_pi = config["NUM_ENVS"] * config["NUM_STEPS"]
    rngs = jax.random.split(rng, num_seeds)
    outs = jax.jit(jax.vmap(make_train(config)))(rngs) # will be a pytree with num_seeds elements
    metrics = outs['metrics']
    # Save results and metrics
    env_dir = os.path.join(run_dir, env_name)
    os.makedirs(env_dir, exist_ok=True)
    # save only the metrics, not the model.
    save_results(outs['metrics'], config, env_name, env_dir)
    os.makedirs(env_dir, exist_ok=True)
    # save only the metrics, not the model.
    
    save_results(metrics, config, env_name, env_dir)
    # Save a plot
    save_plot(env_dir, env_name, steps_per_pi, metrics['returned_episode_returns'].mean(0))
    print(f"Mean Test return on {env_name} is {metrics['mean_test_return']:.2f}")
    print(f"Max Test return on {env_name} is {metrics['max_test_return']:.2f}")
    print(f"Avg. Num Policies on {env_name} is {metrics['mean_test_returns'].shape[-1]}")
    return metrics


if __name__ == '__main__':
    import warnings; warnings.simplefilter('ignore')
    import argparse
    import os
    from datetime import datetime
    from utils import save_plot, save_results, load_config, load_config_dict

    parser = argparse.ArgumentParser(description="Run RL algorithm with config")
    parser.add_argument('--config', type=str, required=True, help="Path to config file")
    parser.add_argument('--envs', type=str, nargs='*', default=[], help="List of environment names to run")
    parser.add_argument('--seed', type=int, default = 0)
    parser.add_argument('--num-seeds', type=int, default = 1)
    parser.add_argument('--tune', action = 'store_true')
    parser.add_argument('--run-suffix', type=str, default = datetime.now().strftime("%Y%m%d_%H%M%S"))
    args = parser.parse_args()
    
    config_path = 'configs/ppo/' + args.config
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"Config file {config_path} not found.")

    # config = load_config(config_path)
    config = load_config_dict(config_path)
    config['ALG'] = 'PPO'
    config['CONFIG'] = args.config
    config["NUM_SEEDS"] = args.num_seeds
    config['SEED'] = args.seed
    print("Loaded configuration:", config)

    run_dir = os.path.join("results", f"prpo/{args.run_suffix}")
    print(f"Saving all results to {run_dir}")

    envs_to_run = args.envs if args.envs else [config['ENV_NAME']]

    if args.tune:
        for env in envs_to_run:
            config['ENV_NAME'] = env
            tune(config, env)

    # Run the algorithm for each environment
    for env_name in envs_to_run:
        print(f"Running environment: {env_name}")
        config['ENV_NAME'] = env_name
        rng = jax.random.PRNGKey(args.seed)
        if args.num_seeds > 1: 
            metrics = train_and_evaluate_seeds(config, env_name, rng, run_dir, args.num_seeds)
        elif args.num_seeds==1:
            steps_per_pi = config["NUM_ENVS"]*config["NUM_STEPS"]
            n_policies = int(config["TOTAL_TIMESTEPS"] // config["NUM_STEPS"] // config["NUM_ENVS"])

            out = jax.jit(make_train(config))(rng)
            metrics = out["metrics"]
            print("Mean return is " , jnp.mean(metrics['returned_episode_returns']))
            print("Max return is " , jnp.max(metrics['returned_episode_returns']))
            print("Num Policies " , len(metrics['returned_episode_returns']))
            
            # Save results and get environment directory
            os.makedirs(run_dir, exist_ok=True)
            print(f"Saving {env_name} results to {run_dir}")
            env_dir = os.path.join(run_dir, env_name)

            save_results(out, config, env_name, env_dir)

            # Generate and save the plot
            save_plot(env_dir, env_name, steps_per_pi, metrics['returned_episode_returns'])
        
        # if args.wandb: 
        #     wandb.log({"env": env_name, **metrics})
        