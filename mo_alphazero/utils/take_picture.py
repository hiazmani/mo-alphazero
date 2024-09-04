import time
import mo_gymnasium as mo_gym
import matplotlib.pyplot as plt

# Setup the environment
env = mo_gym.make('deep-sea-treasure-concave-v0', render_mode='rgb_array')
env.reset()

# Two steps to the right
env.step(3)
env.step(3)

# Render the frame.
img = env.render()

# Save it to disk without any axes or borders.
plt.imshow(img)
plt.axis('off')
plt.savefig('deep_sea_treasure_concave.png', bbox_inches='tight', pad_inches=0)
