# manual_test.py
import numpy as np
from momaland.envs.item_gathering import moitem_gathering_v0

# Use your custom map and settings
env_args = {
    "grid_size": [8, 8],
    "num_items": 9,
    "num_agents": 1,
    "num_objectives": 3,
}
# ... create your map here using map_utils ...
# For now, let's assume a simple map for the test
test_map = np.array([[1, 2, 3, 4]]) # Agent, Item1, Item2, Item3

env = moitem_gathering_v0.raw_env(
    initial_map=test_map,
    pickup_probabilities=[0.95, 0.2, 0.8]
)
obs, info = env.reset()

print("--- Manual Test ---")
# Try to pick up the hard item (type 2, index 1)
# Action 4 is 'right'
obs, rewards, _, _, _ = env.step({"agent_0": 4}) # Move to item 1
obs, rewards, _, _, _ = env.step({"agent_0": 4}) # Move to item 2 (the hard one)

print(f"Attempted to pick up item with 20% chance.")
print(f"Reward received: {rewards['agent_0']}")

if rewards['agent_0'][1] > 0:
    print("SUCCESS! Item was picked up.")
else:
    print("FAILURE! Item was not picked up.")
print("--------------------")
