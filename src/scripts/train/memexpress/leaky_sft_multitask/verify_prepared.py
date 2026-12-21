"""Independent packed-array integrity and SFT-invariance check before training."""
import hashlib,json
from pathlib import Path
import numpy as np
import torch
from common import ROOT
from olmo_core.data.collator import DataCollator
from olmo_core.data.utils import get_labels,get_leaky_labels,get_document_lengths
from olmo_core.data.multitask_boundaries import mask_cpt_boundaries

def file_hash(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for part in iter(lambda:f.read(8*1024*1024),b''):h.update(part)
    return h.hexdigest()

def main():
    root=Path(ROOT)/'packed';mp=root/'manifest.json';report=json.loads(mp.read_text())
    arrays={k:np.load(root/(k+'.npy'),mmap_mode='r+') for k in report['sha256']}
    for k in arrays:assert file_hash(root/(k+'.npy'))==report['sha256'][k]
    # Upgrade an odd-window output from initial prep to an even, all-real stream.
    # Splitting at an existing example boundary preserves every original token.
    if report['padding_only_windows']:
        assert report['padding_only_windows']==1
        last=report['packed_windows']-1;assert not arrays['loss_valid_mask'][last].any()
        before={k:int(a.sum(dtype=np.uint64)) for k,a in arrays.items() if k!='input_ids'}
        for row in range(last-1,-1,-1):
            length=int(arrays['loss_valid_mask'][row].sum());ends=np.flatnonzero(arrays['input_ids'][row,:length]==248044)+1
            if len(ends)<2:continue
            cut=int(ends[len(ends)//2-1]);chunks=[]
            original=arrays['input_ids'][row,:length].copy()
            for k,a in arrays.items():
                second=np.array(a[row,cut:length]);a[last]=248044 if k=='input_ids' else False
                a[last,:len(second)]=second;a[row,cut:]=248044 if k=='input_ids' else False;a.flush()
            assert np.array_equal(original,np.concatenate([arrays['input_ids'][row,:cut],arrays['input_ids'][last,:length-cut]]))
            report.update(split_window=dict(row=row,cut=cut),padding_only_windows=0,real_windows=report['packed_windows']);break
        assert report['padding_only_windows']==0
        for k,total in before.items():assert int(arrays[k].sum(dtype=np.uint64))==total
        report['sha256']={k:file_hash(root/(k+'.npy')) for k in arrays}
    totals=dict(tokens=0,outputs=0,boundaries=0)
    for lo in range(0,report['packed_windows'],128):
        valid=arrays['loss_valid_mask'][lo:lo+128];lm=arrays['label_mask'][lo:lo+128];b=arrays['cpt_boundary_mask'][lo:lo+128]
        assert valid.any(axis=1).all() and lm.any(axis=1).all()
        assert not (b&lm).any() and not (b&~valid).any()
        totals['tokens']+=int(valid.sum());totals['outputs']+=int(lm.sum());totals['boundaries']+=int(b.sum())
    for key in totals:assert totals[key]==sum(x[key] for x in report['realized'].values())
    for index in np.linspace(0,report['packed_windows']-1,64,dtype=int):
        item={k:np.array(a[index]) for k,a in arrays.items()};ids=torch.tensor(item['input_ids'].astype(np.int64))
        item['doc_lens']=get_document_lengths(ids,248044,bos_token_id=None)
        batch=DataCollator(pad_token_id=248044)([item]);regular=get_labels(batch);labels,out=get_leaky_labels(batch)
        masked=mask_cpt_boundaries(labels,out,batch['cpt_boundary_mask'])
        assert torch.equal(regular!=-100,out)
        assert torch.equal(regular[regular!=-100],masked[out])
        assert int((regular!=-100).sum())==int(out.sum())
    report['independent_verification']=dict(passed=True,windows_checked=report['packed_windows'],shifted_sft_windows_checked=64,totals=totals)
    mp.write_text(json.dumps(report,indent=2));Path('/results/manifest.json').write_bytes(mp.read_bytes());print('Prepared stream verified',totals,flush=True)
if __name__=='__main__':main()
