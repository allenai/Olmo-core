import importlib.util
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts/train/memexpress/leaky_sft_multitask'))
from watch_evals import clone_spec, training_complete


def test_requires_successful_exit_not_checkpoint_alone():
    assert not training_complete({'started':'now'})
    assert not training_complete({'exited':'now','exitCode':1})
    assert not training_complete({'exited':'now','exitCode':0,'canceled':'now'})
    assert training_complete({'exited':'now','exitCode':0})
    assert training_complete({'exited':'now'})  # protobuf omits zero-valued scalars


def test_clone_changes_only_arm_and_preserves_launch_controls():
    spec={'budget':'ai2/oe-other','tasks':[{'arguments':['--arms masked-a03 CKPT=run-masked-a03/step16628'], 'resources':{'gpuCount':2},'context':{'priority':'urgent','minRuntime':3600000000000},'constraints':{'cluster':['ai2/jupiter']},'envVars':[{'name':'GIT_REF','value':'fixed-eval-source'}]}]}
    cloned=clone_spec(spec)
    assert cloned['tasks'][0]['arguments']==['--arms masked-a01 CKPT=run-masked-a01/step16628']
    cloned['tasks'][0]['arguments']=spec['tasks'][0]['arguments']
    assert cloned==spec
