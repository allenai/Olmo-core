"""Launch the authorized five arms only after a validated data manifest and smoke."""
import argparse,json,pathlib,re,subprocess,sys
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'leaky_sft'))
from launch_sweep import build_command
from common import ARMS,ROOT

def main():
    p=argparse.ArgumentParser();p.add_argument('--ref',required=True);p.add_argument('--manifest',type=pathlib.Path,required=True);p.add_argument('--smoke-proof',type=pathlib.Path,required=True);p.add_argument('--output-dir',type=pathlib.Path,required=True);p.add_argument('--submit',action='store_true');a=p.parse_args()
    assert re.fullmatch('[0-9a-f]{40}',a.ref)
    report=json.loads(a.manifest.read_text());assert report['validated'] and report['padding_only_windows']==0
    proof=json.loads(a.smoke_proof.read_text());assert proof['passed'] and proof['source_ref']==a.ref
    assert proof['manifest_sha256']==__import__('hashlib').sha256(a.manifest.read_bytes()).hexdigest()
    a.output_dir.mkdir(parents=True,exist_ok=False);plan=[]
    for arm,(alpha,masked) in ARMS.items():
        name='q35-additive-six-source-32k-1ep-20261221-'+arm
        cmd=build_command('a00',name,a.ref,a.output_dir,normalized=True)
        cmd[cmd.index('--')+1]='src/scripts/train/memexpress/leaky_sft_multitask/'+arm+'.py'
        cmd[cmd.index('--install')+1]="python -m pip install -e '.[beaker,fla,wandb,transformers]' 'fla-core==0.4.2' 'flash-linear-attention==0.4.2' 'liger-kernel==0.6.4'"
        cmd[cmd.index('--ref'):cmd.index('--ref')]=['--branch','amandab/leakysft-multitask-20261221']
        plan.append(dict(arm=arm,additive_alpha=alpha,boundary_mask=masked,run_name=name,source_ref=a.ref,data_root=ROOT+'/packed',packed_windows=report['packed_windows'],steps=report['steps_per_epoch'],epochs=1,gpus=2,priority='urgent',cluster='ai2/jupiter-cirrascale-2',min_runtime='1h',command=cmd,status='prepared'))
    (a.output_dir/'plan.json').write_text(json.dumps(plan,indent=2))
    if a.submit:
        assert subprocess.check_output(['git','rev-parse','HEAD']).decode().strip()==a.ref
        assert not subprocess.check_output(['git','status','--porcelain']).strip()
        for row in plan:
            log=a.output_dir/(row['arm']+'.log')
            row['status']='submitting';(a.output_dir/(row['arm']+'-ledger.json')).write_text(json.dumps(row,indent=2))
            with log.open('w') as f:r=subprocess.run(row['command'],stdout=f,stderr=subprocess.STDOUT)
            ids=re.findall(r'https://beaker.org/ex/([A-Z0-9]+)',log.read_text());row.update(status='submitted' if r.returncode==0 else 'failed',experiment_id=ids[-1] if ids else None)
            (a.output_dir/(row['arm']+'-ledger.json')).write_text(json.dumps(row,indent=2));print(row['arm'],row['status'],row['experiment_id'],flush=True);r.check_returncode()
if __name__=='__main__':main()
