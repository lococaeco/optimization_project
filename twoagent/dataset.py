"""Parquet dataset for math problems.

Each row needs ``question``, ``data_source`` and ``reward_model`` (a dict with
``ground_truth``).  ``subset`` is optional and is only used to report
validation accuracy per benchmark.  The files in ``data/`` come from ReMA.
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

KEEP_COLUMNS = ("question", "data_source", "reward_model", "subset")


class MathDataset(Dataset):
    def __init__(self, files, max_samples=None, prompt_key="question"):
        if isinstance(files, str):
            files = [files]
        frames = [pd.read_parquet(f) for f in files]
        df = pd.concat(frames, ignore_index=True)
        if prompt_key != "question":
            df = df.rename(columns={prompt_key: "question"})
        if "subset" not in df.columns:
            df["subset"] = "all"
        self.df = df[[c for c in KEEP_COLUMNS if c in df.columns]].reset_index(drop=True)
        if max_samples:  # first k problems only (quick tests)
            self.df = self.df.iloc[:max_samples]
        print(f"[data] {len(self.df)} problems from {list(files)}")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        return self.df.iloc[i].to_dict()


def collate_fn(rows):
    """Stack tensors; keep everything else as 1-D object arrays (what DataProto expects)."""
    batch = {}
    for key in rows[0]:
        values = [row[key] for row in rows]
        if isinstance(values[0], torch.Tensor):
            batch[key] = torch.stack(values)
        else:
            array = np.empty(len(values), dtype=object)
            array[:] = values
            batch[key] = array
    return batch
