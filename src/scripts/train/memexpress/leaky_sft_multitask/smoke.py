"""Three real Qwen3.5-4B updates on the prepared six-source stream, without checkpoints."""
import os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import build
from olmo_core.train import Duration
from olmo_core.internal.experiment import main

def build_experiment_config(context):
    c=build(context,os.environ['SMOKE_ARM'])
    c.trainer.max_duration=Duration.steps(3)
    c.trainer.metrics_collect_interval=1
    c.trainer.callbacks.pop('checkpointer')
    c.trainer.callbacks['wandb'].enabled=False
    return c
if __name__=='__main__':main(config_builder=build_experiment_config)
