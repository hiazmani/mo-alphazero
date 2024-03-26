def _sequential_halving(self):
    pass


def _gumbel_top_k(self) -> np.ndarray:
    """Perform the Gumbel top-k trick to sample from a categorical distribution."""
    gumbel_scale = 1.0
    k = np.max(self.num_actions, 5)
    gumbel_sample = self.np_generator.gumbel(loc=0.0, scale=gumbel_scale, size=(self.num_actions,))
    logits = np.zeros_like(self.num_actions)
    noisy_logits = logits + gumbel_sample
    top_k = np.argsort(noisy_logits)[::-1][:k]
    top_k_q_values = np.zeros((k, self.num_objectives))
    sigma = lambda x: x
    values = noisy_logits[top_k] + sigma(top_k_q_values)
    utilities = self.u_func(values, normalise=False)
    return np.argmax(utilities)


def gumbel_policy(self, state: State, accrued_reward: Vector) -> tuple[Policy, Vector]:
    pass