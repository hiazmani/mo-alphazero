from typing import Any
from mo_alphazero.agents.vec_mo_alphazero import VecMOAlphaZero
from mo_alphazero.agents.stochastic_agent import StochasticAgent


class VecStochasticMOAlphaZero(VecMOAlphaZero, StochasticAgent):
    """A multi-objective AlphaZero agent with a vectorial critic for stochastic environments."""

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        self.agent_type = "VecStochasticMOAlphaZero"
