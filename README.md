# DISCO - Distributional Search with Complex Objective
This repo contains all the code necessary to reproduce the results for the paper _Model-Based Reinforcement Learning 
in Multi-Objective Environments with a Distributional Critic_. This paper introduced **DISCO**, a model-based reinforcement learning agent that can handle multi-objective Markov Decision Processes (MOMDPs). The agent uses a distributional critic to estimate the value of states and actions in the MOMDP. The agent is based on the AlphaZero algorithm and is able to learn a policy that can handle multiple objectives simultaneously.

# Structure
The repo is structured as follows:
- `agents` contains the agents used in the paper. This includes customized versions of AlphaZero and Gumbel-AlphaZero that are designed to work in multi-objective MDPs.
- `analysis` contains the code to analyse the results of the experiments.
- `configs` contains configuration files for the experiments.
- `data` contains an implementation of the replay buffer used in the experiments.
- `environments` contains code to setup the environments used in the experiments.
- `experiments` contains code to run the experiments.
- `networks` contains the neural networks used in the experiments.
- `optimisation` contains the code to run the hyperparameter optimisation.
- `trees` implements various trees used by the model-based agents.
- `utility` contains utility functions to be used by agents in the MOMDP.
- `utils` contains various helper functions.

There are also jobscripts to run experiments on a cluster.

## Citation

If you use this code or the results in your research, please use the following BibTeX entry:

```
@inproceedings{ropke2024modelbased,
  author       = "Röpke, Willem and Roijers, Diederik M and Nowé, Ann and Radulescu, Roxana and Baier, Hendrik",
  title        = "Model-Based Reinforcement Learning in Multi-Objective Environments with a Distributional Critic",
  booktitle    = "Proceedings of the Multi-Objective Decision Making Workshop 2024 (MODeM-24)",
  year         = "2024",
  month        = "10",
}
```
