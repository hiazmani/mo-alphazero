from typing import Any
from mo_alphazero.agents.scalar_mo_gumbelzero import ScalarMOGumbelZero
from mo_alphazero.agents.stochastic_agent import StochasticAgent


class ScalarStochasticMOGumbelZero(ScalarMOGumbelZero, StochasticAgent):
    """A multi-objective GumbelZero agent with a scalar critic for stochastic environments."""

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        self.agent_type = "ScalarStochasticMOGumbelZero"
