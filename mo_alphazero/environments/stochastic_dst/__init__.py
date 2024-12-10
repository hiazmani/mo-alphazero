from gymnasium.envs.registration import register


register(
    id="deep-sea-treasure-stochastic-v0",
    entry_point="mo_alphazero.environments.stochastic_dst.stochastic_dst:StochasticDST",
    max_episode_steps=100,
)