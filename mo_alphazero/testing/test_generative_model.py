import torch

from omegaconf import DictConfig, OmegaConf
from torch.utils.data import TensorDataset
from mo_alphazero.networks import init_network, init_trainer
from mo_alphazero.testing.data import setup_dataset


def test_model(dataset: TensorDataset, config: DictConfig, num_iters: int = 10, num_samples: int = 10):
    num_objectives = dataset.tensors[-1].shape[-1]
    model = init_network(
        obs_dim=(1,),
        num_objectives=num_objectives,
        num_actions=1,
        config=config
    )
    trainer = init_trainer(model, config)
    states = torch.zeros((num_samples, 1))
    accrued_rewards = torch.zeros((num_samples, num_objectives))

    for i in range(num_iters):
        res = trainer.train(dataset)
        print(f'Training results: {res}')

        sampled_vecs = model.sample(
            state=states,
            accrued_reward=accrued_rewards,
        )
        print(f'Samples: {sampled_vecs}')


if __name__ == '__main__':
    model = 'ddpm'
    seed = None
    if seed is not None:
        torch.manual_seed(seed)

    vec1 = torch.tensor([5, 0])
    vec2 = torch.tensor([0, 5])
    vec3 = torch.tensor([-5, 5])
    vec1_repeats = 200
    vec2_repeats = 500
    vec3_repeats = 300
    dataset = setup_dataset(
        vectors=torch.stack([vec1, vec2, vec3]),
        repeats=torch.tensor([vec1_repeats, vec2_repeats, vec3_repeats]),
        shuffle=True,
        noise_std=0.1,
    )
    config = OmegaConf.load(f'../configs/critic/{model}.yaml')
    config.use_cnn = False
    test_model(dataset, config)