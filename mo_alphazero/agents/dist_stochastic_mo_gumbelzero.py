from typing import Any
from mo_alphazero.agents.dist_mo_gumbelzero import DistMOGumbelZero
from mo_alphazero.agents.stochastic_agent import StochasticAgent


class DistStochasticMOGumbelZero(DistMOGumbelZero, StochasticAgent):
    """A multi-objective GumbelZero agent with a distributional critic for stochastic environments."""

    def __init__(self, **kwargs: Any):
        super().__init__(agent_type="dist_stochastic_mo_gumbelzero", **kwargs)
