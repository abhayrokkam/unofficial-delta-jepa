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
    """Standardize actions shared by predictor inputs and LDAD targets."""

    def __init__(self, mean, std):
        self.normalize = ZScoreNormalizer(mean, std)

    def __call__(self, sample):
        action = sample['action'].float()
        sample['action'] = self.normalize(action)
        return sample

def require_new_export_directory(path):
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(
            f'{path}: existing run artifacts must not be overwritten. '
            'Use a new output_model_name or STABLEWM_HOME for a corrected-split run.'
        )

def split_trajectories(dataset, val_count=50, test_count=500, seed=3072, goal_offset_steps=0):
    """Keep short training windows while reserving control-eligible holdouts."""
    episodes = np.random.default_rng(seed).permutation(
        np.flatnonzero(dataset.lengths >= dataset.span),
    )
    minimum_length = max(dataset.span, goal_offset_steps + 1)
    holdouts = episodes[dataset.lengths[episodes] >= minimum_length]
    if len(holdouts) < val_count + test_count:
        raise ValueError(
            f'Requested {val_count} validation and {test_count} test trajectories; '
            f'available {len(holdouts)} with minimum_length={minimum_length}. '
            'Use a dataset with sufficient control-eligible trajectories.'
        )
    val, test = holdouts[:val_count], holdouts[val_count:val_count + test_count]
    train = episodes[~np.isin(episodes, np.concatenate([val, test]))]
    if not len(train):
        raise ValueError('No training trajectories remain after validation/test holdouts.')
    splits = {'val': val, 'test': test, 'train': train}
    return trajectory_subsets(dataset, splits), splits

def trajectory_subsets(dataset, splits):
    clip_episodes = np.array([ep for ep, _ in dataset.clip_indices])
    return {
        key: torch.utils.data.Subset(
            dataset, np.flatnonzero(np.isin(clip_episodes, ids)).tolist(),
        ) for key, ids in splits.items()
    }

def load_training_data(path, dataset, dataset_name):
    """Reuse a paired run's saved splits and predictor action statistics."""
    with np.load(path, allow_pickle=False) as saved:
        if str(saved['dataset_name']) != dataset_name:
            raise ValueError(f'{path}: use the saved dataset name/path {saved["dataset_name"]!s}.')
        splits = {key: saved[key].copy() for key in ('train', 'val', 'test')}
        mean = torch.from_numpy(saved['action_mean'].copy())
        std = torch.from_numpy(saved['action_std'].copy())
    return trajectory_subsets(dataset, splits), splits, mean, std

def fit_action_stats(dataset, episodes):
    actions = dataset.get_col_data('action')
    rows = np.concatenate([
        np.arange(dataset.offsets[ep], dataset.offsets[ep] + dataset.lengths[ep])
        for ep in episodes
    ])
    actions = torch.from_numpy(actions[rows])
    actions = actions[~torch.isnan(actions).any(dim=1)]
    return actions.mean(0), actions.std(0, correction=0)
