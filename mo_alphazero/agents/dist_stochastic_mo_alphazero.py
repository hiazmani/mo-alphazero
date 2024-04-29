from typing import Any
from mo_alphazero.agents.dist_mo_alphazero import DistMOAlphaZero
from mo_alphazero.agents.stochastic_agent import StochasticAgent


class DistStochasticMOAlphaZero(DistMOAlphaZero, StochasticAgent):
    """A multi-objective AlphaZero agent with a distributional critic for stochastic environments."""
    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        self.agent_type = "DistStochasticMOAlphaZero"
