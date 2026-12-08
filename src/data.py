import numpy as np
import torch

from torch.utils.data import Dataset, DataLoader


class SleepyRatDataset(Dataset):
    def __init__(self, split_file, channel_indices=(0,)):
        with np.load(split_file, allow_pickle=False) as data:
            self.epochs = data["epochs"][:, channel_indices, :]
            self.labels = data["labels"]
            self.recording_ids = data["recording_ids"]
            self.epoch_indices = data["epoch_indices"]

        self.epochs = torch.from_numpy(self.epochs).to(dtype=torch.float32)
        self.labels = torch.from_numpy(self.labels).to(dtype=torch.long)

    def __len__(self):
        return len(self.epochs)

    def __getitem__(self, index):
        epoch = self.epochs[index].flatten()
        label = self.labels[index]

        return epoch, label

def create_dataloaders(normalized_dir, batch_size, channel_indices=(0,)):
    training_dataset = SleepyRatDataset(
        normalized_dir / "train.npz",
        channel_indices=channel_indices,
    )

    validation_dataset = SleepyRatDataset(
        normalized_dir / "validation.npz",
        channel_indices=channel_indices,
    )

    training_loader = DataLoader(
        training_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    return training_loader, validation_loader