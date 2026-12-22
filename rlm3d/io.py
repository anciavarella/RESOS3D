"""Names of the data files and results files that are written after every finished item."""
import csv
from pathlib import Path

import numpy as np


def data_name(quantity, channel, p, dt, t_max, method, delta=None, k_max=None):
    """File name in the form given in PLAN.md."""
    name = (f"{quantity}_{channel}_a{p.a:g}_l{p.l_max}_Nr{p.n_r}_om{p.omega:g}"
            f"_dt{dt:g}_T{t_max:g}_{method}")
    if delta is not None:
        name += f"_del{delta:g}_k{k_max}"
    return name + ".npz"


def save_new(path, **arrays):
    """Write an npz file. An existing file is not overwritten."""
    with open(path, "xb") as fh:
        np.savez(fh, **arrays)


class ResultsFile:
    """CSV file to which one row is appended per item, so that an interrupted scan can be resumed."""

    def __init__(self, path, keys):
        self.path, self.keys, self.done = Path(path), keys, set()
        if self.path.exists():
            with open(self.path, newline="") as fh:
                self.done = {tuple(r[k] for k in keys) for r in csv.DictReader(fh)}

    def _key(self, item):
        return tuple("" if item[k] is None else str(item[k]) for k in self.keys)   # as in the file

    def has(self, item):
        return self._key(item) in self.done

    def append(self, row):
        new = not self.path.exists()
        with open(self.path, "a", newline="") as fh:
            w = csv.DictWriter(fh, list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        self.done.add(self._key(row))
