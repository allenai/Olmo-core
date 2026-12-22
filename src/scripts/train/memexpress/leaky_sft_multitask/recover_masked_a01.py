"""Full-state recovery of masked alpha=.1; asynchronous saves with a longer finalization wait."""
import json, os, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import build
from olmo_core.internal.experiment import main, SubCmd
from olmo_core.train.checkpoint import Checkpointer

RUN='q35-additive-six-source-32k-1ep-20261221-masked-a01'


def validate_checkpoint(path):
    import torch
    from torch.distributed.checkpoint import FileSystemReader
    path=Path(path)
    assert Checkpointer.dir_is_checkpoint(str(path)),f'Incomplete checkpoint: {path}'
    states=[torch.load(path/'train'/f'rank{rank}.pt',map_location='cpu',weights_only=False) for rank in range(2)]
    steps=[state['global_step'] for state in states]
    assert steps[0]==steps[1]==int(path.name.removeprefix('step'))
    assert steps[0]>=12000 and steps[0]<16628,steps
    for state in states:
        assert state['data_loader'] and state['rng']
    metadata=FileSystemReader(path/'model_and_optim').read_metadata()
    assert any('optim' in key for key in metadata.state_dict_metadata),'Optimizer state missing'
    assert metadata.storage_data
    files={}
    for item in metadata.storage_data.values():
        file=path/'model_and_optim'/item.relative_path
        size=files.setdefault(str(file),file.stat().st_size)
        assert size>=item.offset+item.length,(file,size,item.offset,item.length)
    report=dict(checkpoint=str(path),step=steps[0],state_keys=list(states[0]),data_loader=states[0]['data_loader'],shard_files=len(files),shard_bytes=sum(files.values()),optimizer_state_present=True,rank_states=2)
    print('Recovery checkpoint verified: '+json.dumps(report,default=str),flush=True)
    if os.environ.get('RANK','0')=='0':
        Path('/results/recovery-checkpoint.json').write_text(json.dumps(report,indent=2,default=str))
    return report


def build_experiment_config(context):
    assert context.run_name==RUN,'Recovery must keep the original save folder and run name'
    cfg=build(context,'masked-a01')
    cfg.trainer.callbacks['checkpointer'].save_async=True
    cfg.trainer.callbacks['checkpointer'].final_save_async=True
    cfg.trainer.callbacks['checkpointer'].finalize_timeout=600.0
    cfg.trainer.load_optim_state=True
    cfg.trainer.load_trainer_state=True
    # Never silently restart from the CPT base if no resumable checkpoint exists.
    cfg.trainer.load_path=cfg.trainer.save_folder
    if context.cmd==SubCmd.train:
        latest=Checkpointer.latest_checkpoint(cfg.trainer.save_folder)
        validate_checkpoint(latest)
        cfg.trainer.load_path=latest
    return cfg

if __name__=='__main__':main(config_builder=build_experiment_config)
