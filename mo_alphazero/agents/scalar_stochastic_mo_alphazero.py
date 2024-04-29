from typing import Any
from mo_alphazero.agents.scalar_mo_alphazero import ScalarMOAlphaZero
from mo_alphazero.agents.stochastic_agent import StochasticAgent


class ScalarStochasticMOAlphaZero(ScalarMOAlphaZero, StochasticAgent):
    """A multi-objective AlphaZero agent with a scalar critic for stochastic environments."""

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        self.agent_type = "ScalarStochasticMOAlphaZero"
