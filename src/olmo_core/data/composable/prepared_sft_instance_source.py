"""Immutable, audited packed SFT arrays, including an optional CPT boundary sidecar."""
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from .instance_source import InstanceSource, InstanceSourceConfig


@dataclass
class PreparedSFTInstanceSourceConfig(InstanceSourceConfig):
    root: str
    def build(self, work_dir):
        return PreparedSFTInstanceSource(self.root, work_dir)


class PreparedSFTInstanceSource(InstanceSource):
    def __init__(self, root, work_dir):
        root = Path(root)
        raw = (root / 'manifest.json').read_bytes()
        self.manifest = json.loads(raw)
        assert self.manifest['validated'] is True
        self._fingerprint = hashlib.sha256(raw).hexdigest()
        super().__init__(work_dir=work_dir, sequence_length=self.manifest['sequence_length'], label='six-source-fixed')
        self.arrays = {}
        for key, dtype in [('input_ids',np.uint32),('label_mask',np.bool_),('loss_valid_mask',np.bool_),('cpt_boundary_mask',np.bool_)]:
            a = np.load(root / (key+'.npy'), mmap_mode='r')
            assert a.dtype == dtype and a.shape == (self.manifest['packed_windows'],self.sequence_length)
            self.arrays[key] = a
    @property
    def fingerprint(self): return self._fingerprint
    def children(self): return []
    def __len__(self): return self.manifest['packed_windows']
    def __getitem__(self, idx):
        idx = self.validate_index(idx)
        return {k:np.array(v[idx],copy=True) for k,v in self.arrays.items()}
