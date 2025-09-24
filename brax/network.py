import flax.linen as nn
import jax.numpy as jnp
import distrax
from typing import Sequence
from flax.linen.initializers import constant, orthogonal

class ActorCritic(nn.Module):
    action_dim: Sequence[int]
    activation: str = "tanh"

    def setup(self):
        if self.activation == "relu":
            activation = nn.relu
        else:
            activation = nn.tanh
        
        self.actor_mean = nn.Sequential(
            [   nn.Dense(256, kernel_init=orthogonal(jnp.sqrt(2)), bias_init=constant(0.0)), 
                activation,
                nn.Dense(256, kernel_init=orthogonal(jnp.sqrt(2)), bias_init=constant(0.0)),
                activation,
                nn.Dense(self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0))
            ]
        )
        self.actor_logtstd = self.param("log_std", nn.initializers.zeros, (self.action_dim,))

        self.critic = nn.Sequential([
            nn.Dense(256, kernel_init=orthogonal(jnp.sqrt(2)), bias_init=constant(0.0)),
            activation,
            nn.Dense(256, kernel_init=orthogonal(jnp.sqrt(2)), bias_init=constant(0.0)),
            activation,
            nn.Dense(1, kernel_init=orthogonal(0.01), bias_init=constant(0.0))
        ])

    def __call__(self, x):
        actor_mean = self.actor_mean(x)
        pi = distrax.MultivariateNormalDiag(actor_mean, jnp.exp(self.actor_logtstd))
        critic = self.critic(x)
        return pi, jnp.squeeze(critic, axis=-1)
    def policy(self, x):
        actor_mean = self.actor_mean(x)
        policy = distrax.MultivariateNormalDiag(actor_mean, jnp.exp(self.actor_logtstd))
        return policy
    def value(self, x):
        critic = self.critic(x)
        return critic.squeeze(-1)
    def act(self, x, key):
        policy = self.policy(x)
        action = policy.sample(seed=key)
        return action.squeeze()
