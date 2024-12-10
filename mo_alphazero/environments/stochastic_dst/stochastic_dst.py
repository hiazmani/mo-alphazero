from typing import Any, SupportsFloat

import numpy as np

from mo_gymnasium.envs.deep_sea_treasure.deep_sea_treasure import DeepSeaTreasure


DEFAULT_STDS = np.array(
    [
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0.1, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0.1, 0.1, 0.1, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0.1, 0.1, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0.1, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0.1, 0],
    ]
)

class StochasticDST(DeepSeaTreasure):
    def __init__(
            self,
            treasure_stds: np.ndarray = DEFAULT_STDS,
            fuel_lambda: float = 0.15,
            **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.treasure_stds = treasure_stds
        self.fuel_lambda = fuel_lambda

    def step(self, action: int) -> tuple[np.ndarray, SupportsFloat, bool, bool, dict]:
        state, vec_reward, finished, terminated, info = super().step(action)
        std = self.treasure_stds[tuple(self.current_state)]
        vec_reward[0] += self.np_random.normal(loc=0, scale=std)
        vec_reward[1] -= self.np_random.poisson(lam=self.fuel_lambda)
        return state, vec_reward, finished, terminated, info


if __name__ == "__main__":
    import mo_gymnasium as mo_gym
    import mo_alphazero.environments.stochastic_dst

    env = mo_gym.make("deep-sea-treasure-stochastic-v0", render_mode="human")
    terminated = False
    env.reset()
    while True:
        env.render()
        obs, r, terminated, truncated, info = env.step(env.action_space.sample())
        print(r)
        if terminated or truncated:
            env.reset()