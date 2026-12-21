"""Three real Qwen3.5-4B updates on the prepared six-source stream, without checkpoints."""
import os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import build,ROOT
from dataclasses import dataclass
import numpy as np
from olmo_core.data.composable.instance_source import InstanceSourceConfig
from olmo_core.data.composable.prepared_sft_instance_source import PreparedSFTInstanceSource
from olmo_core.train import Duration
from olmo_core.internal.experiment import main

class SmokeSource(PreparedSFTInstanceSource):
    def __init__(self,root,work_dir):
        super().__init__(root,work_dir)
        docs=[];boundaries=[];outputs=[]
        for lo in range(0,self.manifest['packed_windows'],128):
            valid=self.arrays['loss_valid_mask'][lo:lo+128]
            docs.extend(((self.arrays['input_ids'][lo:lo+128]==248044)&valid).sum(axis=1).tolist())
            boundaries.extend(self.arrays['cpt_boundary_mask'][lo:lo+128].sum(axis=1).tolist())
            outputs.extend(self.arrays['label_mask'][lo:lo+128].sum(axis=1).tolist())
        self.rows=list(map(int,np.argsort(docs)[-2:]))+list(map(int,np.argsort(boundaries)[-2:]))+list(map(int,np.argsort(outputs)[:2]))
        self._fingerprint+='-smoke-'+str(self.rows)
        print('Smoke rows',self.rows,'maximum examples/window',max(docs),flush=True)
    def __len__(self):return 6
    def __getitem__(self,index):return {k:np.array(a[self.rows[self.validate_index(index)]],copy=True) for k,a in self.arrays.items()}

@dataclass
class SmokeSourceConfig(InstanceSourceConfig):
    def build(self,work_dir):return SmokeSource(ROOT+'/packed',work_dir)

def build_experiment_config(context):
    c=build(context,os.environ['SMOKE_ARM'])
    c.dataset=[SmokeSourceConfig()]
    c.trainer.max_duration=Duration.steps(3)
    c.trainer.metrics_collect_interval=1
    c.trainer.callbacks.pop('checkpointer')
    c.trainer.callbacks['wandb'].enabled=False
    return c
if __name__=='__main__':main(config_builder=build_experiment_config)
