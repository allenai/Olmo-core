"""Validate the v3 five-task data and final multitask checkpoints before evaluation."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path('/weka/oe-training-default/ai2-llm/checkpoints')
BUNDLE = ROOT / 'prasanns/_eval_bundle_eval500_v3'
PREFIX = 'q35-additive-six-source-32k-1ep-20261221-'
ARMS = {'sft': (None, False), 'masked-a01': (.1, True), 'masked-a03': (.3, True), 'masked-a05': (.5, True), 'unmasked-a03': (.3, False)}
FILES = {
 'contra': dict(zip(['2k','8k','16k','32k'],[f'contradiction_eval_pubmed_realistic_n{n}_k3.jsonl' for n in [100,190,385,765]])),
 'nq': dict(zip(['3k','8k','16k','32k'],[f'nq_validation_k{n}_600.jsonl' for n in [20,50,100,200]])),
 'outlier': dict(zip(['3k','8k','16k','32k'],[f'outlier_wiki100w_n{n}_k3_eval_600.jsonl' for n in [22,55,110,220]])),
 'rerank': dict(zip(['3k','8k','16k'],[f'msmarco_trainhn_eval_k{n}_500.jsonl' for n in [20,50,100]])),
 'oolong': dict(zip(['8k','16k','32k','64k'],[f'oolong_test_synth_ctx{n}_spliteval.jsonl' for n in [8192,16384,32768,65536]])),
}
XL = {'contra':'contradiction_eval_pubmed_realistic_n*_k3_xlong_64k.jsonl', 'nq':'nq_validation_k*_xlong_64k.jsonl', 'outlier':'outlier_wiki100w_n*_k3_eval_xlong_64k.jsonl','rerank':'msmarco_trainhn_eval_k*_xlong_64k.jsonl'}


def checkpoint(arm):
    p = ROOT / 'amandab' / (PREFIX+arm) / 'step16628'
    for f in ['config.json','.metadata.json','model_and_optim/.metadata','train/rank0.pt','train/rank1.pt']:
        assert (p/f).stat().st_size > 0, str(p/f)
    c=json.loads((p/'config.json').read_text())
    t=c['train_module']; alpha,mask=ARMS[arm]
    assert t.get('additive_leaky_sft_alpha') == alpha, t
    assert t.get('cpt_boundary_mask',False) == mask, t
    assert t.get('normalized_leaky_sft_alpha') is None
    assert t.get('cpt_loss_scaler') is None
    return dict(path=str(p),config=c)


def data():
    result={}
    for task,base in FILES.items():
        paths={r:BUNDLE/task/f for r,f in base.items()}
        if task in XL:
            hits=sorted((BUNDLE/task).glob(XL[task]))
            assert len(hits)==1,(task,hits)
            paths['64k']=hits[0]
        result[task]={}
        for rung,p in paths.items():
            h=hashlib.sha256();count=0
            with p.open('rb') as f:
                for line in f:
                    h.update(line)
                    if line.strip():json.loads(line);count+=1
            assert count >= 500,(p,count)
            result[task][rung]=dict(path=str(p),resolved_path=str(p.resolve()),sha256=h.hexdigest(),available_examples=count,bytes=p.stat().st_size)
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--arms',required=True);ap.add_argument('--data',action='store_true');ap.add_argument('--out',default='/results/preflight.json');a=ap.parse_args()
    report={'checkpoints':{arm:checkpoint(arm) for arm in a.arms.split(',')}}
    if a.data:report['data']=data()
    Path(a.out).write_text(json.dumps(report,indent=2));print('Verified checkpoints:',list(report['checkpoints']), 'data rungs:',sum(map(len,report.get('data',{}).values())),flush=True)
