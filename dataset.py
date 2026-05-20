
import h5py
import torch
from torch.utils.data import Dataset
import numpy as np

class PCamH5Dataset(Dataset):
    """
    Expects:
      X file has dataset key 'x' with shape [N, 96, 96, 3] uint8
      Y file has dataset key 'y' with shape [N, 1] uint8 or int
    """
    def __init__(self, x_h5_path, y_h5_path, transform=None):
        self.x_h5_path = x_h5_path
        self.y_h5_path = y_h5_path
        self.transform = transform

        # Open once to read length
        with h5py.File(self.x_h5_path, "r") as fx:
            self.length = fx["x"].shape[0]

        self._fx = None
        self._fy = None

    def _ensure_open(self):
        if self._fx is None:
            # Increase chunk cache size to 1MB per file (default is 1MB, maybe increase more?)
            # rdcc_nbytes checks chunk cache. PCam chunks are small, so default might be ok.
            self._fx = h5py.File(self.x_h5_path, "r", swmr=True, libver='latest')
        if self._fy is None:
            self._fy = h5py.File(self.y_h5_path, "r", swmr=True, libver='latest')

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        self._ensure_open()

        try:
            img = self._fx["x"][idx]     # (96,96,3) uint8
            y   = self._fy["y"][idx]     # (1,) or scalar
        except Exception as e:
            # Fallback re-open if handle is stale
            self._fx = h5py.File(self.x_h5_path, "r", swmr=True)
            self._fy = h5py.File(self.y_h5_path, "r", swmr=True)
            img = self._fx["x"][idx]
            y   = self._fy["y"][idx]

        # Fix scalar deprecation warning
        if hasattr(y, "shape") and y.shape and y.shape != ():
             y = int(y.item())
        else:
             y = int(y)

        # to tensor CHW float
        # Using numpy operations is faster than torch conversion for division usually
        img = img.astype(np.float32) / 255.0
        img = torch.from_numpy(img).permute(2,0,1)  # [3,96,96]
        
        if self.transform is not None:
            img = self.transform(img)

        return img, torch.tensor(y, dtype=torch.float32)

def train_transform(x):
    # x is [3,96,96] float in [0,1]
    # Random flips
    if torch.rand(1).item() < 0.5:
        x = torch.flip(x, dims=[2])  # horizontal
    if torch.rand(1).item() < 0.5:
        x = torch.flip(x, dims=[1])  # vertical
    # Normalize [-1, 1]
    x = (x - 0.5) / 0.5
    return x

def eval_transform(x):
    x = (x - 0.5) / 0.5
    return x
