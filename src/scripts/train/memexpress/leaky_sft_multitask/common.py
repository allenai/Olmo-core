"""Five controlled six-source additive CPT trials at 32K.

Control: regular SFT. Readout: per-task scores and loss, matched data exposure.
CPT gradient scale and masked target count intentionally differ; all other training
settings inherit the validated two-GPU contradiction experiment. This is a new
32K pilot, not a reproduction of historical 256K multitask training.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'leaky_sft'))
from _qwen35_contradiction_common import build_leaky_experiment, BASE_CHECKPOINT
from olmo_core.data.composable.prepared_sft_instance_source import PreparedSFTInstanceSourceConfig

ROOT='/weka/oe-training-default/amandab/leakysft/multitask-filter32k-20261221-r2'
ARMS={'sft':(None,False),'masked-a01':(.1,True),'masked-a03':(.3,True),'masked-a05':(.5,True),'unmasked-a03':(.3,False)}
WEIGHTS={'contradiction':2.,'nq':1.,'oolong':1.,'rerank':1.5,'outlier':1.5}
RATIOS={k:.75*v/sum(WEIGHTS.values()) for k,v in WEIGHTS.items()};RATIOS['dolci']=.25

def build(context,arm):
    if context.overrides:raise ValueError('Sweep overrides are disabled')
    alpha,mask=ARMS[arm]
    cfg=build_leaky_experiment(context,arm='a00',normalized=True)
    cfg.dataset=[PreparedSFTInstanceSourceConfig(root=ROOT+'/packed')]
    cfg.data_loader.work_dir=ROOT+'/loader-cache'
    cfg.train_module.normalized_leaky_sft_alpha=None
    cfg.train_module.additive_leaky_sft_alpha=alpha
    cfg.train_module.cpt_boundary_mask=mask
    cfg.trainer.callbacks['wandb'].group='AdditiveLeakySFT-six-source-32k-20261221'
    return cfg
