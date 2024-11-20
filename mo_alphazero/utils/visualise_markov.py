import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from mo_alphazero.environments.analytical_mdps import MDP, CategoricalMDP, NormalMDP
from mo_alphazero.utils.generate_mdp import generate_mdp


def visualise_mc(mdp: MDP | CategoricalMDP | NormalMDP):
    """Visualise a Markov chain as a directed graph. States are drawn as circles and transitions as arrows. Each
    transition is labelled with the probability of transitioning from the source state to the target state and the
    reward associated with the transition."""
    assert mdp.num_actions == 1, "This function supports only Markov chains."

    G = nx.MultiDiGraph()
    fig, ax = plt.subplots(figsize=(8, 8))
    for state in range(mdp.num_states):
        G.add_node(state)
    for state in range(mdp.num_states):
        for next_state in range(mdp.num_states):
            prob = mdp.transition[state, 0, next_state]
            reward = mdp.reward[state, 0, next_state].tolist()
            if prob > 0:
                G.add_edge(state, next_state, prob=prob, reward=reward)

    pos = nx.shell_layout(G)  # Use spring layout for better visual appeal
    nx.draw_networkx_nodes(G, pos, node_size=700, node_color="#ffa600", ax=ax)
    nx.draw_networkx_labels(G, pos, font_size=12, font_color="#003f5c", ax=ax)
    for edge in G.edges():
        rad = 0.1 if edge[1] not in mdp.terminal_states else 0
        nx.draw_networkx_edges(
            G,
            pos,
            edgelist=[(edge[0], edge[1])],
            connectionstyle=f'arc3, rad = {rad}',
            arrowsize=15,
            alpha=0.7,
            edge_color="#bc5090",
            ax=ax,
            min_target_margin=12,
            min_source_margin=12,
        )
    labels = {
        tuple(edge): f"{attrs['prob']:.2f}\n{attrs['reward']}"
        for *edge, attrs in G.edges(keys=True, data=True)
    }
    nx.draw_networkx_edge_labels(
        G,
        pos,
        edge_labels=labels,
        label_pos=0.3,
        font_color="#bc5090",
        font_size=10,
        bbox={"alpha": 0},
        ax=ax,
    )
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    num_states = 5
    num_actions = 1
    num_objectives = 2
    min_reward = np.zeros(num_objectives)
    max_reward = np.ones(num_objectives)
    terminal_states = np.array([num_states - 1])
    mc = generate_mdp(
        num_states=num_states,
        num_actions=num_actions,
        num_objectives=num_objectives,
        transition_type="general",
        reward_type="deterministic",
        min_reward=min_reward,
        max_reward=max_reward,
        terminal_states=terminal_states,
        sparsity=0.3,
    )
    visualise_mc(mc)
