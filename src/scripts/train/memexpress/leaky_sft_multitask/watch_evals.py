"""Launch alpha=.1's five final-checkpoint evals once, after successful training.

Runs on a CPU Beaker job. Shared durable state plus deterministic experiment names
make automatic watcher retries safe across scheduler preemptions.
"""
import argparse
import fcntl
import json
import time
from pathlib import Path

from beaker import Beaker, BeakerExperimentSpec
from beaker.exceptions import BeakerNotFoundError, BeakerNameConflictError
from google.protobuf.json_format import MessageToDict
from eval_preflight import checkpoint


def clone_spec(spec):
    """Reuse the exact masked-.3 evaluation environment and source ref."""
    raw=json.dumps(spec).replace('masked-a03','masked-a01')
    result=json.loads(raw)
    # The API's get_spec() omits workload-level budget metadata.
    result['budget']='ai2/oe-other'
    assert 'masked-a03' not in raw and 'masked-a01' in raw
    for task in result['tasks']:
        assert task['resources']['gpuCount']==2
        assert task['context']['priority']=='urgent'
        assert task['context']['minRuntime']==3600000000000
        assert task['constraints']['cluster']==['ai2/jupiter']
    return result


def training_complete(status):
    return bool(status.get('exited')) and status.get('exitCode',0)==0 and not status.get('canceled')


def write(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2));tmp.replace(path)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--training',required=True);ap.add_argument('--templates',required=True);ap.add_argument('--state-dir',required=True);a=ap.parse_args()
    templates=json.loads(a.templates);assert set(templates)=={'contra','nq','outlier','rerank','oolong'}
    root=Path(a.state_dir);root.mkdir(parents=True,exist_ok=True)
    lock=(root/'watcher.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX)
    ledger=root/'watcher-ledger.json';state=json.loads(ledger.read_text()) if ledger.exists() else dict(training_experiment_id=a.training,status='watching',jobs={})
    b=Beaker.from_env();workspace=b.workspace.get('ai2/flex2')
    while True:
        try:
            training=b.workload.get(a.training)
            jobs=[next(iter(b.job.list(task=t,limit=1))) for t in training.experiment.tasks]
            state['training_jobs']=[dict(id=j.id,status=MessageToDict(j.status)) for j in jobs]
            write(ledger,state)
            if not jobs or not all(training_complete(MessageToDict(j.status)) for j in jobs):
                print('Waiting for successful training completion',state['training_jobs'],flush=True);time.sleep(60);continue
            checkpoint('masked-a01')
            for task,template in templates.items():
                name=f'ev-multitask-masked-a01-{task}-64k-20261222'
                spec=clone_spec(b.experiment.get_spec(b.workload.get(template)).to_json())
                entry=state['jobs'].setdefault(task,dict(name=name,status='prepared',template_experiment_id=template,spec=spec,min_runtime='1h'))
                write(ledger,state)
                try:
                    launched=b.workload.get('amandab/'+name)
                except BeakerNotFoundError:
                    try:launched=b.experiment.create(spec=BeakerExperimentSpec.from_json(spec),name=name,workspace=workspace)
                    except BeakerNameConflictError:launched=b.workload.get('amandab/'+name)
                # Do not accept a name collision with an unrelated experiment.
                actual=b.experiment.get_spec(launched).to_json()
                assert actual['tasks'][0]['arguments']==spec['tasks'][0]['arguments']
                entry.update(status='submitted',beaker_experiment_id=launched.experiment.id)
                write(ledger,state);print('Submitted',task,launched.experiment.id,flush=True)
            state['status']='submitted_all';write(ledger,state)
            Path('/results/watcher-ledger.json').write_text(ledger.read_text());return
        except Exception as exc:
            state['last_error']=repr(exc);write(ledger,state);print('Watcher will retry:',repr(exc),flush=True);time.sleep(60)

if __name__=='__main__':main()
