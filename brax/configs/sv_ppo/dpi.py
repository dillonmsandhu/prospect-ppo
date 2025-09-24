config = {
    "TOTAL_TIMESTEPS": 5e7,
    "NUM_ENVS": 128,
    "NUM_STEPS": 64,
    "GAMMA": 0.99,
    "GAE_LAMBDA": 0.8,
    "CLIP_EPS": 0.2,
    "VF_CLIP": 0.2,
    "ENT_COEF": 0.001,
    "ENV_NAME": "hopper",
    "STANDARDIZE_GAE": False,
    "NETWORK_CONFIG": {
        "LR": 2.5e-3,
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
    "V_DIFF_THRESHOLD": 0.05,
    "CONSECUTIVE_STABLE_ITERS": 16,
    "MAX_PI_ITERS": 256,
    "MIN_IS_RATIO": 0
}
