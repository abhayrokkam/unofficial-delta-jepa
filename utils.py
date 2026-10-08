import numpy as np
import torch
from stable_pretraining import data as dt
from lightning.pytorch.callbacks import Callback

def get_img_preprocessor(source: str, target: str, img_size: int = 224):
    imagenet_stats = dt.dataset_stats.ImageNet
    to_image = dt.transforms.ToImage(**imagenet_stats, source=source, target=target)
    resize = dt.transforms.Resize(img_size, source=source, target=target)
    return dt.transforms.Compose(to_image, resize)


class ZScoreNormalizer:
    """Picklable z-score normalizer — uses a class instead of a closure so it
    survives pickle when DataLoader workers are spawned (required by LanceDataset)."""

    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def __call__(self, x):
        return ((x - self.mean) / self.std).float()


def get_column_normalizer(dataset, source: str, target: str):
    """Get normalizer for a specific column in the dataset."""
    col_data = dataset.get_col_data(source)
    data = torch.from_numpy(np.array(col_data))
    data = data[~torch.isnan(data).any(dim=1)]
    mean = data.mean(0, keepdim=True).clone()
    std = data.std(0, keepdim=True).clone()
    return dt.transforms.WrapTorchTransform(ZScoreNormalizer(mean, std), source=source, target=target)

class SaveCkptCallback(Callback):
    """Callback to save model checkpoint after each epoch using save_pretrained."""

    def __init__(self, run_name, cfg, epoch_interval: int = 1):
        super().__init__()
        self.run_name = run_name
        self.cfg = cfg
        self.epoch_interval = epoch_interval

    def on_train_epoch_end(self, trainer, pl_module):
        super().on_train_epoch_end(trainer, pl_module)

        if trainer.is_global_zero:
            if (trainer.current_epoch + 1) % self.epoch_interval == 0:
                self._save(pl_module.model, trainer.current_epoch + 1)

            if (trainer.current_epoch + 1) == trainer.max_epochs:
                self._save(pl_module.model, trainer.current_epoch + 1)

    def _save(self, model, epoch):
        from stable_worldmodel.wm.utils import save_pretrained
        save_pretrained(
            model,
            run_name=self.run_name,
            config=self.cfg,
            filename=f'weights_epoch_{epoch}.pt',
        )

class ActionPreprocessor:
    """Normalize predictor inputs and retain unnormalized LDAD targets."""

    def __init__(self, mean, std, num_steps):
        self.normalize = ZScoreNormalizer(mean, std)
        self.num_steps = num_steps

    def __call__(self, sample):
        action = sample['action'].float()
        sample['raw_action'] = action.reshape(self.num_steps, -1).clone()
        sample['action'] = self.normalize(action)
        return sample


def split_trajectories(dataset, val_count=50, test_count=500, seed=3072):
    """Hold out complete trajectories, then select their dataset windows."""
    episodes = np.flatnonzero(dataset.lengths >= dataset.span)
    episodes = np.random.default_rng(seed).permutation(episodes)
    assert len(episodes) > val_count + test_count
    splits = {
        'val': episodes[:val_count],
        'test': episodes[val_count:val_count + test_count],
        'train': episodes[val_count + test_count:],
    }
    clip_episodes = np.array([ep for ep, _ in dataset.clip_indices])
    subsets = {
        key: torch.utils.data.Subset(
            dataset, np.flatnonzero(np.isin(clip_episodes, ids)).tolist(),
        ) for key, ids in splits.items()
    }
    return subsets, splits


def fit_action_stats(dataset, episodes):
    actions = dataset.get_col_data('action')
    rows = np.concatenate([
        np.arange(dataset.offsets[ep], dataset.offsets[ep] + dataset.lengths[ep])
        for ep in episodes
    ])
    actions = torch.from_numpy(actions[rows])
    actions = actions[~torch.isnan(actions).any(dim=1)]
    return actions.mean(0), actions.std(0, correction=0)
