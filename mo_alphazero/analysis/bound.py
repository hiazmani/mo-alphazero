import jax
import numpy as np
import jax.numpy as jnp


def lipschitz_bound(vast, arr):
    pass


def strong_convexity_bound(vast, vast_grad, arr, l=1):
    res = np.dot(vast_grad, arr - vast) + l / 2 * np.linalg.norm(arr - vast) ** 2
    return res > 0


vast = np.array([5, 5])
vast_grad = np.array([1, 1])

# Visualise the bounds for vectors between [0, 10]
x = np.linspace(0, 10, 100)
y = np.linspace(0, 10, 100)
X, Y = np.meshgrid(x, y)
Z = np.zeros(X.shape)

for i in range(X.shape[0]):
    for j in range(X.shape[1]):
        Z[i, j] = strong_convexity_bound(vast, vast_grad, np.array([X[i, j], Y[i, j]]))

import matplotlib.pyplot as plt
plt.contourf(X, Y, Z, levels=1)
plt.colorbar()

# Also visualise vast
plt.scatter(vast[0], vast[1], color='red')

# Note to self: Everything in green means that the bound is true and so the point is infeasible

plt.show()

