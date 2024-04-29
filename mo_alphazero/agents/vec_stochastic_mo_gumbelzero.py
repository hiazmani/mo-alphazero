from typing import Any
from mo_alphazero.agents.vec_mo_gumbelzero import VecMOGumbelZero
from mo_alphazero.agents.stochastic_agent import StochasticAgent


class VecStochasticMOGumbelZero(VecMOGumbelZero, StochasticAgent):
    """A multi-objective GumbelZero agent with a vectorial critic for stochastic environments."""

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        self.agent_type = "VecStochasticMOGumbelZero"
