## SV-PPO:
# 1. V-Trace
# 2. No Negative Advantage
# 3. Target Policy updated only upon convergence 
import jax
import jax.numpy as jnp
import numpy as np
from flax.training.train_state import TrainState
import optax
import gymnax
from wrappers import (  BraxGymnaxWrapper, 
                        ClipAction, 
                        VecEnv, 
                        NormalizeVecObservation, 
                        NormalizeVecReward
)
from gymnax.wrappers.purerl import LogWrapper# from utils import batch_evaluate
from utils import get_lr, shuffle_and_batch, Transition
from network import ActorCritic
import distrax

def bidirectional_kl_mvn(dist1, dist2):
    """Compute KL 1 and KL 2 bidirectionally using multinomial nomral"""
    # Shared computations
    log_det_1 = log_abs_determinant(dist1)
    log_det_2 = log_abs_determinant(dist2)
    
    # Mean difference (same for both directions, just sign flips)
    mean_diff = dist2.mean() - dist1.mean()
    
    # The expensive parts - inverse scale operators
    inv_scale_1 = inv_scale_operator(dist1)
    inv_scale_2 = inv_scale_operator(dist2)
    
    # KL(dist1 || dist2)
    kl_12 = (log_det_2 - log_det_1 + 
             0.5 * (-num_dims + 
                   squared_frobenius_norm(inv_scale_2(scale_matrix(dist1))) +
                   squared_frobenius_norm(inv_scale_2(mean_diff))))
    
    # KL(dist2 || dist1) - reuse computations
    kl_21 = (log_det_1 - log_det_2 + 
             0.5 * (-num_dims +
                   squared_frobenius_norm(inv_scale_1(scale_matrix(dist2))) +
                   squared_frobenius_norm(inv_scale_1(-mean_diff))))  # Note sign flip
    
    return kl_12, kl_21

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

def get_vtrace_and_gae(traj_batch, last_val, pi, γ, λ, bar_rho=1.0, min_retrace_ratio = 0.05):
    """
    Computes V-trace targets and importance-sampled GAE.
    
    The V-trace target uses:
      c_t = min(λ, π(a_t|s_t) / μ(a_t|s_t))
      ρ_t = min(bar_rho, π(a_t|s_t) / μ(a_t|s_t))
      
    With these choices, V-trace reduces to TD(λ) in the on-policy case.
    
    Returns:
      gae_advantages: Advantages computed with importance sampling.
      vtrace_targets: V-trace targets for each time step.
    """
    # Compute importance sampling ratios
    pi = pi.policy(traj_batch.obs)
    pi_logit = pi.log_prob(traj_batch.action)
    
    is_ratio = jnp.exp(pi_logit - traj_batch.log_prob)
    is_ratio = jnp.where(jnp.abs(is_ratio-1) < 1e-3, 1.0, is_ratio)
    
    # Clip importance ratios
    ρ = jnp.minimum(bar_rho, is_ratio)  # For TD error correction
    c = jnp.clip(is_ratio, min_retrace_ratio, λ)        # For trace length

    # Get value estimates
    v = traj_batch.value

    # Bootstrap from last time step using provided last_val
    bootstrap_value = traj_batch.reward[-1] + γ * last_val * (1 - traj_batch.done[-1])
    
    def vtrace_scan(carry, xs):
        vtrace_value, next_value = carry
        transition, ρ_t, c_t = xs
        delta = (transition.reward + γ * next_value * (1 - transition.done) - transition.value)
        vtrace_value = transition.value + ρ_t * delta + γ * c_t * (1 - transition.done) * (vtrace_value - next_value)
        return (vtrace_value, transition.value), vtrace_value
    
    def gae_scan(carry, xs): # Retrace style IS.
        gae, next_value = carry
        transition, c_t = xs
        delta = (transition.reward + γ * next_value * (1 - transition.done) - transition.value)
        gae = delta + γ * c_t * (1 - transition.done) * gae
        return (gae, transition.value), gae

    # Run backward scan
    _, vtrace_values = jax.lax.scan(
        f=vtrace_scan,
        init=(bootstrap_value, last_val),
        xs=jax.tree.map(lambda x: x[:-1], (traj_batch, ρ, c)),
        reverse=True,
        unroll=16,
    )
    _, gae = jax.lax.scan(
        f= gae_scan,
        init=(jnp.zeros_like(last_val), last_val),
        xs=(traj_batch, c),
        reverse=True,
        unroll=16,
    )
    
    vtrace_values = jnp.concatenate([vtrace_values, bootstrap_value[None]], axis=0)
    
    return gae, vtrace_values

# SV-PPO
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
    if config["NETWORK_CONFIG"]["NORMALIZE_REW"]:
        env = NormalizeVecReward(env, config["GAMMA"])

    def standardize_gae(g): return standardize_no_sign_flip(g)
    def pre_process_adv(a): return center_preserve_sign(a)

    def train(rng):
        network = ActorCritic(env.action_space(env_params).shape[0], activation=config["NETWORK_CONFIG"]["ACTIVATION"])
        
        class PPO_FQE_TrainState(TrainState):
            """Flax TrainState, but makes it easier to call actor-critic specialized functions"""
            
            def policy(self, x):
                return self.apply_fn(self.params, x, method=network.policy)

            def get_v(self, x):
                return self.apply_fn(self.params, x, method=network.value)

            def act(self, x, rng):
                return self.apply_fn(self.params, x, method=network.act, key=rng)

        rng, _rng = jax.random.split(rng)
        init_x = jnp.zeros(env.observation_space(env_params).shape)
        network_params = network.init(_rng, init_x)
        
        lr = get_lr(config["NETWORK_CONFIG"], total_grad_steps)
        
        tx = optax.chain(
                optax.clip_by_global_norm(config["NETWORK_CONFIG"]["MAX_GRAD_NORM"]),
                optax.adamw(learning_rate=lr, eps=1e-5),
        )
        train_state = PPO_FQE_TrainState.create(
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
            def _env_step(env_step_state, unused):
                train_state, env_state, last_obs, rng = env_step_state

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
                env_step_state = (train_state, env_state, obsv, rng)
                return env_step_state, transition
            # end env_step
            
            pi, train_state, env_state, last_obs, rng, idx, stable_count, pi_idx, pi_num = runner_state
            
            env_step_state = (train_state, env_state, last_obs, rng)
            env_step_state, traj_batch = jax.lax.scan(
                _env_step, env_step_state , None, config["NUM_STEPS"]
            )
            (train_state, env_state, last_obs, rng) = env_step_state
            # compute the policy value on all observations for convergence measurement
            sampling_pi = train_state.policy(traj_batch.obs)
            
            # CALCULATE ADVANTAGE
            _, last_val = network.apply(train_state.params, last_obs)
            advantages, targets = get_vtrace_and_gae(
                traj_batch, last_val, pi, config['GAMMA'], config['GAE_LAMBDA'],
                min_retrace_ratio = config['MIN_IS_RATIO']
            )            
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
                        ).clip(-config["VF_CLIP"], config["VF_CLIP"])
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
                
                n_transitions = traj_batch.done.shape[0] * traj_batch.done.shape[1]
                n_minibatches = n_transitions // config['MINIBATCH_SIZE']
                minibatches = jax.tree.map(
                    lambda x: shuffle_and_batch(_rng, x, n_minibatches),
                    (traj_batch, advantages, targets)
                ) # batch, gae, target
                train_state, total_loss = jax.lax.scan(
                    _update_minbatch, train_state, minibatches
                )
                update_state = (train_state, traj_batch, advantages, targets, rng)
                return update_state, total_loss
            # end update_epoch
            
            advantages = pre_process_adv(advantages) # center, but preserve sign
            update_state = (train_state, traj_batch, advantages, targets, rng)
            update_state, loss_info = jax.lax.scan(
                _update_epoch, update_state, None, config["NUM_EPOCHS"]
            )
            train_state, _, _, _, rng = update_state
            metric = traj_batch.info
            
            # NEW: Update pi
            # "policy improvement step"
            new_pi, new_v = network.apply(train_state.params, traj_batch.obs)
            return_scale = jnp.mean(jnp.abs(targets))
            v_diff_scaled = jnp.mean(jnp.abs(traj_batch.value - new_v)) / (return_scale + 1e-8)
            lr_scale = jnp.log(config['NETWORK_CONFIG']['LR']) / jnp.log(lr(train_state.step) + 1e-16)
            kl = sampling_pi.kl_divergence(new_pi) 

            metric['kl'] = kl.mean()
            metric['kl_max'] = kl.max()
            metric['v_diff'] = v_diff_scaled
            # metric['kl_2'] = kl_2.mean()
            # metric['kl_2_max'] = kl_2.max()

            # Logic for checking stability:
            # if v_diff_scaled < threshold: 
            #   stable_count +=1
            # if stable_count >= consecutive_stable_iters:
            #   pi <- new pi 
            #   pi_num += 1
            #   pi_idx = 0
            #   stable_count = 0
            # else if (stable_count = 0 or stable_count < consecutive_stable_iters):
            #   pi_idx += 1
            
            policy_converge = (jnp.mean(jnp.sqrt(kl/2)) <= config['KL_THRESHOLD'] * lr_scale)
            v_converge  = (v_diff_scaled <= config['V_DIFF_THRESHOLD'] * lr_scale)
            is_stable = jnp.logical_and(policy_converge, v_converge)  # bool
            
            stable_count = (stable_count+1) * is_stable.astype(jnp.int32) # if stable, increment
            
            update_pi = jnp.logical_or( stable_count >= config['CONSECUTIVE_STABLE_ITERS'],
                                        pi_idx-1 >= config['MAX_PI_ITERS'] 
            )
            # update the policy:
            pi = jax.lax.cond(update_pi, lambda _ : train_state, lambda _: pi, None)
            stable_count *= (1-update_pi.astype(jnp.int32)) # reset to 0 if updated pi
            pi_num += update_pi.astype(jnp.int32) # add 1 if updated pi (which pi are we on)
            pi_idx = (pi_idx + 1) * (1-update_pi.astype(jnp.int32)) # reset to 0 if updated, otherwise + 1
            metric['update_pi'] = update_pi
            
            runner_state = (pi, train_state, env_state, last_obs, rng, idx+1, stable_count, pi_idx, pi_num)

            return runner_state, metric
        # end update_step

        rng, _rng = jax.random.split(rng)
        initial_runner_state = (train_state, train_state, env_state, obsv, _rng, 0, 0, 0, 1)
        runner_state, metrics = jax.lax.scan(
            _update_step, initial_runner_state, None, config["NUM_UPDATES"]
        )
        return {"runner_state": runner_state, "metrics": metrics}
    return train
    # end make_train

def tune(in_config, env_name):
    """Hyperparameter sweep with wandb."""
    import wandb
    import copy
    alg_name = "IS_PPO"
    project_name = f"{alg_name}_hyperparam_tuning"

    def wrapped_make_train():
        wandb.init(project=project_name)

        config = copy.deepcopy(in_config)
        for k, v in dict(wandb.config).items():
            if k in config:
                config[k] = v
            elif k in config["NETWORK_CONFIG"]:
                config["NETWORK_CONFIG"][k] = v  # Update nested keys
            else:
                print(f"Warning: Unknown hyperparameter '{k}' ignored.")

        print("running experiment with params:", config)

        rng = jax.random.PRNGKey(config["SEED"])
        rngs = jax.random.split(rng, config["NUM_SEEDS"])
        train_vjit = jax.jit(jax.vmap(make_train(config)))
        outs = jax.block_until_ready(train_vjit(rngs))
        
        metrics = outs['metrics'] # (N_SEEDS, 1220, 64, 128), can be 0 in the first axis.
        returns = metrics['returned_episode_returns'].squeeze()
        print("finished, returns shape is ")
        metrics['mean_test_return'] = jnp.mean(returns)
        metrics['max_test_return'] = jnp.max(returns.mean(-1)) # average over the 128 parallel envs, then take the max.
        wandb.log({
            'mean_test_return': metrics['mean_test_return'],
            'max_test_return': metrics['max_test_return'],}
        )
        wandb.finish()

    sweep_config = {
        "name": f"{alg_name}_{env_name}",
        "method": "bayes",
        "metric": {
            "name": "max_test_return",
            "goal": "maximize",
        },
        'parameters': {
            "CLIP_EPS": {'values': [0.1, 0.2]}, 
            "VF_CLIP": {'values': [0.1, 0.2, 1, 100]},  
            "CONSECUTIVE_STABLE_ITERS": {'values': [0, 1, 4, 16]},  
            "V_DIFF_THRESHOLD": {'values': [0.01, .05, 0.1, 0.5, 1]},  
            "STANDARDIZE_GAE": {'values': [True, False]},  
            "NORMALIZE_REW": {'values': [True, False]}, 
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
    metrics['pi_num'] = outs['runner_state'][-1]
    # Save results and metrics
    env_dir = os.path.join(run_dir, env_name)
    os.makedirs(env_dir, exist_ok=True)
    # save only the metrics, not the model.
    metrics['mean_test_returns'] = metrics['returned_episode_returns'].mean(-1).mean(-1) # (num_seeds, total_grad_steps)
    metrics['mean_test_return'] = jnp.mean(metrics['mean_test_returns'])
    metrics['max_test_return'] = jnp.mean(jnp.max(metrics['returned_episode_returns'].mean(-1).mean(-1),axis=1))
    
    save_results({"returned_episode_returns" : metrics['mean_test_returns']}, config, env_name, env_dir)
    # Save a plot
    save_plot(env_dir, env_name, steps_per_pi, jnp.mean(metrics['returned_episode_returns'].mean(-1).mean(-1),axis=0))
    
    metrics['mean_test_return'] = jnp.mean(metrics['returned_episode_returns'])
    metrics['max_test_return'] = jnp.mean(jnp.max(metrics['returned_episode_returns'].mean(-1).mean(-1),axis=1))
    print(f"Mean Test return on {env_name} is {metrics['mean_test_return']:.2f}")
    print(f"Max Test return on {env_name} is {metrics['max_test_return']:.2f}")
    print(f"Avg. Num Policies on {env_name} is {jnp.mean(outs['runner_state'][-1][-1]):.2f}")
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
    
    config_path = 'configs/is_ppo/' + args.config
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"Config file {config_path} not found.")
    config = load_config_dict(config_path)
    config['ALG'] = 'IS_PPO'
    config['CONFIG'] = args.config
    config["NUM_SEEDS"] = args.num_seeds
    config["SEED"] = args.seed
    print("Loaded configuration:", config)

    # Generate a timestamp for the entire run and create a main run directory
    run_dir = os.path.join("results", f"is_ppo/{args.run_suffix}")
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
        try:
            if args.num_seeds > 1:
                metrics = train_and_evaluate_seeds(config, env_name, rng, run_dir, args.num_seeds)
            elif args.num_seeds==1:
                steps_per_pi = config["NUM_ENVS"]*config["NUM_STEPS"]
                n_policies = int(config["TOTAL_TIMESTEPS"] // config["NUM_STEPS"] // config["NUM_ENVS"])

                out = jax.jit(make_train(config))(rng)
                metrics = out["metrics"]
                print(metrics['returned_episode_returns'].shape)
                print("Mean return is " , jnp.mean(metrics['returned_episode_returns']))
                print("Max return is " , jnp.max(metrics['returned_episode_returns'].mean(-1)))
                # print("Num Policies " , len(metrics['returned_episode_returns']))
                print("Num Policies " , out['runner_state'][-1])
                
                # Save results and get environment directory
                os.makedirs(run_dir, exist_ok=True)
                print(f"Saving {env_name} results to {run_dir}")
                env_dir = os.path.join(run_dir, env_name)

                save_results(out, config, env_name, env_dir)

                # Generate and save the plot
                save_plot(env_dir, env_name, steps_per_pi, metrics['returned_episode_returns'].mean(-1).mean(-1).reshape(-1))
        except Exception as e:
            print(e)
            print("Continuing to next environment.")
            continue
        # if args.wandb: 
        #     wandb.log({"env": env_name, **metrics})
        