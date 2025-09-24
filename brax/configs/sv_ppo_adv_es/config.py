config = {
    "TOTAL_TIMESTEPS": 5e7,
    "NUM_ENVS": 2048,
    "NUM_STEPS": 10,
    "GAMMA": 0.99,
    "GAE_LAMBDA": 0.95,
    "CLIP_EPS": 0.2,
    "VF_CLIP": 0.2,
    "ENT_COEF": 0.001,
    "ENV_NAME": "hopper",
    "STANDARDIZE_GAE": "both_no_flip", # minibatch, minibatch_no_flip, batch_no_flip, both_no_flip
    "NETWORK_CONFIG": {
        "LR": 3e-4,
        "LR_END": 1e-5,
        "NUM_EPOCHS": 4, 
        "MINIBATCH_SIZE": 1024,
        "ACTIVATION": 'tanh',
        "MAX_GRAD_NORM": 1.0,
        "VF_COEF": 0.5,
        "NORMALIZE_ENV": True,
        "NORMALIZE_REW": True,
        "LR_SCHEDULE": "linear"
    },
    "DEBUG": True,
    "V_DIFF_THRESHOLD": 0.1,
    "A_BUFFER": 0.1, # higher value, harder to converge. 0 means equality converges.
    "CONSECUTIVE_STABLE_ITERS": 0,
    "MAX_PI_ITERS": 32,
    "MIN_IS_RATIO": 0
}
