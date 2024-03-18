import os
import torch
import json
import uuid
from typing import Optional, Sequence
from mo_alphazero.custom_types import Vector, RolloutResults


class Checkpointer:
    def __init__(
            self,
            model: torch.nn.Module,
            optimizer: torch.optim.Optimizer,
            exp_id: str,
            checkpoint_dir: str = "checkpoints",
    ):
        """Initialise the checkpointer."""
        self.model = model
        self.optimizer = optimizer
        self.exp_id = exp_id
        self.chkpt_dir_name = checkpoint_dir
        self.exp_chkpt_dir = self._get_dir(self.chkpt_dir_name, self.exp_id)

        self.curr_chkpt = 0
        self.available_checkpoints = self.get_available_checkpoints()

    @property
    def last_checkpoint(self) -> int:
        """Return the last checkpoint."""
        if not self.available_checkpoints:
            return self.curr_chkpt
        return self.available_checkpoints[-1]

    @staticmethod
    def _get_dir(prefix: str, suffix: int | str, create_dir=True) -> str | bool:
        """Get the path of a checkpoint."""
        suffix = str(suffix)
        path = os.path.join(prefix, str(suffix))
        if create_dir:
            os.makedirs(path, exist_ok=True)
        else:
            if not os.path.exists(path):
                return False
        return path

    def get_available_checkpoints(self) -> list[int]:
        """Get the available checkpoints as a tuple of their index and path."""
        checkpoints = [int(f) for f in os.listdir(self.exp_chkpt_dir) if f.isdigit()]
        return sorted(checkpoints)

    def new_checkpoint_available(self, search_disk: bool = False) -> bool:
        """Check if a new model is available."""
        if search_disk:
            self.available_checkpoints = self.get_available_checkpoints()
        return self.curr_chkpt < self.last_checkpoint

    def save_checkpoint(self):
        """Save a new checkpoint to a file."""
        new_chkpt = self.curr_chkpt + 1
        chkpt_dir = self._get_dir(self.exp_chkpt_dir, new_chkpt)
        os.makedirs(chkpt_dir, exist_ok=True)
        chkpt_path = os.path.join(chkpt_dir, f'chkpt.pt')
        chkpt = {
            'model': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
        }
        torch.save(chkpt, chkpt_path)
        self.available_checkpoints.append(new_chkpt)

    def _load_chkpt(self, chkpt_id: int) -> int:
        """Load a checkpoint from a file."""
        self.curr_chkpt = chkpt_id
        chkpt_dir = self._get_dir(self.exp_chkpt_dir, chkpt_id, create_dir=False)
        chkpt_path = os.path.join(chkpt_dir, 'chkpt.pt')
        chkpt = torch.load(chkpt_path)
        self.model.load_state_dict(chkpt['model'])
        self.optimizer.load_state_dict(chkpt['optimizer'])
        return chkpt_id

    def load_last_checkpoint(self) -> int:
        """Load the last checkpoint from a file."""
        if self.last_checkpoint == self.curr_chkpt:
            return self.curr_chkpt
        else:
            return self._load_chkpt(self.last_checkpoint)

    def load_checkpoint(self, chkpt_id: int = None) -> int:
        """Load the model from a file."""
        if chkpt_id not in self.available_checkpoints:
            print(f'Checkpoint {chkpt_id} does not exist.')
            return -1
        else:
            return self._load_chkpt(chkpt_id)

    def save_results(self, results: RolloutResults):
        """Save results by writing the expected utility and normalised expected utility to a file."""
        chkpt_dir = self._get_dir(self.exp_chkpt_dir, self.curr_chkpt)
        result_path = os.path.join(chkpt_dir, f"{uuid.uuid4()}.json")
        with open(result_path, 'w') as f:
            json.dump(results, f)

    def load_result(self, chkpt: Optional[int] = None) -> tuple[float, float]:
        """Load results from a checkpoint."""
        chkpt = self.curr_chkpt if chkpt is None else chkpt
        chkpt_dir = self._get_dir(self.exp_chkpt_dir, chkpt)
        result_files = [os.path.join(chkpt_dir, f) for f in os.listdir(chkpt_dir) if f.endswith('.json')]

        if not result_files:
            return 0, 0

        eu = 0
        neu = 0
        num_samples = 0

        for f_path in result_files:  # Load the results from the checkpoint.
            with open(f_path) as f:
                results = json.load(f)
                num_samples = results['num_samples']
                eu += results['eu'] * num_samples
                neu += results['neu'] * num_samples
                num_samples += num_samples

        # Average the results.
        eu /= num_samples
        neu /= num_samples
        return eu, neu
