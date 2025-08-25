import gymnasium as gym
import numpy as np
from gymnasium import spaces


class ItemGatheringWrapper(gym.Wrapper):
    """
    A wrapper for MO-ItemGathering that unnests the observation tuple
    and reshapes the map observation for the CNN.
    """
    def __init__(self, env: gym.Env):
        super().__init__(env)
        # The original observation space is a Tuple: (agent_id, map_array)
        assert isinstance(self.observation_space, spaces.Tuple), "This wrapper is designed for Tuple observation spaces."

        # We only want the map part, which is the second element in the tuple
        map_obs_space = self.observation_space.spaces[1]
        assert isinstance(map_obs_space, spaces.Box), "The second element of the observation space should be a Box."

        # The original map is 2D (H, W). We need to add a channel dimension for the CNN.
        old_shape = map_obs_space.shape
        # New shape will be (1, H, W)
        new_shape = (1, *old_shape)

        # Update the wrapper's observation space to reflect the change
        self.observation_space = spaces.Box(
            low=np.min(map_obs_space.low),
            high=np.max(map_obs_space.high),
            shape=new_shape,
            dtype=map_obs_space.dtype
        )

    def step(self, action):
        # The underlying env returns a tuple observation: (agent_id, map_array)
        obs_tuple, reward, terminated, truncated, info = self.env.step(action)

        # Extract the map (second element) and add a channel dimension
        map_obs = obs_tuple[1]
        cnn_obs = np.expand_dims(map_obs, axis=0)  # from (H, W) to (1, H, W)

        return cnn_obs, reward, terminated, truncated, info

    def reset(self, **kwargs):
        # The underlying env returns a tuple observation: (agent_id, map_array)
        obs_tuple, info = self.env.reset(**kwargs)

        # Extract the map (second element) and add a channel dimension
        map_obs = obs_tuple[1]
        cnn_obs = np.expand_dims(map_obs, axis=0)  # from (H, W) to (1, H, W)

        return cnn_obs, info
