import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from mo_alphazero.networks.wgan import WGAN

WGAN_EPOCHS = 500
NUM_CRITIC_UPDATES = 5
GRAD_LAMBDA = 10

vec1 = torch.tensor([124, -19])
vec1_repeats = 50
vec2 = torch.tensor([8, -8])
vec2_repeats = 30
vec3 = torch.tensor([1, -1])
vec3_repeats = 20

dataset = torch.cat([vec1.repeat(vec1_repeats, 1), vec2.repeat(vec2_repeats, 1), vec3.repeat(vec3_repeats, 1)], dim=0)
dataset = torch.cat([dataset, dataset, dataset, dataset, dataset, dataset, dataset, dataset, dataset, dataset], dim=0)

torch.manual_seed(0)


def _gradient_penalty(
        wgan,
        states: torch.Tensor,
        accrued_rewards: torch.Tensor,
        real_returns: torch.Tensor,
        fake_returns: torch.Tensor
) -> torch.Tensor:
    epsilon = torch.rand((real_returns.shape[0], 1))
    x = epsilon * real_returns + (1 - epsilon) * fake_returns
    x_out = wgan.forward_critic(x, states, accrued_rewards)
    grads = torch.autograd.grad(
        outputs=x_out,
        inputs=x,
        grad_outputs=torch.ones_like(epsilon),
        create_graph=True,
        retain_graph=True,
    )[0]
    grad_norm = torch.norm(grads, p=2, dim=-1)
    penalty = torch.mean((grad_norm - 1) ** 2)
    return penalty


def _critic_update(
        wgan,
        critic_optimiser,
        states: torch.Tensor,
        accrued_rewards: torch.Tensor,
        returns: torch.Tensor
) -> tuple[float, float]:
    """Update the critic using the WGAN update rule."""
    samples = wgan.forward_generator(states, accrued_rewards)
    critic_samples = wgan.forward_critic(samples, states, accrued_rewards)
    critic_returns = wgan.forward_critic(returns, states, accrued_rewards)
    gradient_penalty = _gradient_penalty(wgan, states, accrued_rewards, returns, samples)
    critic_loss = torch.mean(critic_samples - critic_returns + GRAD_LAMBDA * gradient_penalty)
    critic_optimiser.zero_grad()
    critic_loss.backward()
    critic_optimiser.step()
    return critic_loss.item(), gradient_penalty.item()


def _generator_update(
        wgan,
        generator_optimiser,
        states: torch.Tensor,
        accrued_rewards: torch.Tensor
) -> float:
    """Update the generator using the WGAN update rule."""
    samples = wgan.forward_generator(states, accrued_rewards)
    critic_samples = wgan.forward_critic(samples, states, accrued_rewards)
    generator_loss = -torch.mean(critic_samples)
    generator_optimiser.zero_grad()
    generator_loss.backward()
    generator_optimiser.step()
    return generator_loss.item()


def plot_critic_losses(critic_losses):
    plt.plot(critic_losses)
    plt.xlabel('Step')
    plt.ylabel('Critic loss')
    plt.show()


def wgan_test():
    wgan = WGAN(
        obs_dim=1,
        num_objectives=2,
        critic_hidden_dims=(256, 256, 256, 256),
        generator_hidden_dims=(256, 256, 256, 256),
        critic_activation_fn=nn.GELU,
        generator_activation_fn=nn.GELU,
        latent_space='normal',
    )
    critic_optimiser = torch.optim.Adam(wgan.critic.parameters(), lr=0.0003)
    generator_optimiser = torch.optim.Adam(wgan.generator.parameters(), lr=0.0003)

    dataloader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=True)
    critic_losses = []
    for _ in range(WGAN_EPOCHS):  # We only collect the loss metrics from the last WGAN epoch.
        for i in range(NUM_CRITIC_UPDATES):
            returns = next(iter(dataloader))
            states = torch.zeros((returns.shape[0], 1))
            accrued_rewards = torch.zeros((returns.shape[0], 2))
            critic_loss, gradient_penalty = _critic_update(wgan, critic_optimiser, states, accrued_rewards, returns)
            critic_losses.append(-critic_loss)

        returns = next(iter(dataloader))
        states = torch.zeros((returns.shape[0], 1))
        accrued_rewards = torch.zeros((returns.shape[0], 2))
        generator_loss = _generator_update(wgan, generator_optimiser, states, accrued_rewards)

    samples = wgan.forward_generator(torch.tensor([0]), torch.tensor([0, 0]), num_samples=20)
    plot_critic_losses(critic_losses)
    print(samples)


if __name__ == '__main__':
    wgan_test()
