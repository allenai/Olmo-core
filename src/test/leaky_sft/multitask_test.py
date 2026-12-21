"""Frozen contracts for task-aware CPT boundary targets and prepared data."""
import numpy as np
import pytest
import torch
from olmo_core.data.collator import DataCollator
from olmo_core.data.multitask_boundaries import boundary_token_indices, mask_cpt_boundaries

class CharTokenizer:
    def decode(self, ids, **kwargs): return ''.join(map(chr, ids))
    def __call__(self, text, **kwargs):
        return {'input_ids':list(map(ord,text)), 'offset_mapping':[(i,i+1) for i in range(len(text))]}

@pytest.mark.parametrize('task,text,heads',[
 ('contradiction','Instructions\nClaim 1: A\nClaim 2: B\nAnswer', ['Claim 1:', 'Claim 2:']),
 ('nq','Question\n\nDocument [1] (Title: A): x\n\nDocument [2]: y', ['Document [1]', 'Document [2]']),
 ('outlier','### Input:\nDocument [1](Title: A) x\n\nDocument [2](Title: B) y', ['Document [1]', 'Document [2]']),
 ('oolong','Instructions\nDate || User || Label\n2020-01-01 || a || b\n2020-01-02 || c || d', ['Date ||','2020-01-01','2020-01-02']),
])
def test_boundaries(task,text,heads):
    got=boundary_token_indices(list(map(ord,text)),[False]*len(text),task,CharTokenizer())
    assert got==[text.index(h) for h in heads]

def test_dolci_is_never_masked():
    text='Claim 1: quoted example\nDocument [1]: quoted example'
    assert boundary_token_indices(list(map(ord,text)),[False]*len(text),'dolci',CharTokenizer())==[]

def test_outputs_protected_and_missing_headers_fail():
    text='Claim 1: input\nClaim 2: output';cut=text.index('Claim 2:')
    assert boundary_token_indices(list(map(ord,text)),[i>=cut for i in range(len(text))],'contradiction',CharTokenizer())==[0]
    with pytest.raises(ValueError):boundary_token_indices([65],[False],'nq',CharTokenizer())

def test_boundary_shift_and_sft_invariance():
    labels=torch.tensor([[11,12,13,14,-100]])
    out=torch.tensor([[False,False,True,False,False]])
    boundary=torch.tensor([[False,True,False,True,False]])
    got=mask_cpt_boundaries(labels,out,boundary)
    assert got.tolist()==[[-100,12,13,14,-100]]
    assert torch.equal(got[out],labels[out])
    assert (got!=-100).sum()==3
    with pytest.raises(ValueError):mask_cpt_boundaries(labels,out,boundary[:,:2])

def test_collator_preserves_boundary_sidecar_and_pads_false():
    items=[dict(input_ids=[1,2,3],cpt_boundary_mask=[False,True,False]),dict(input_ids=[4],cpt_boundary_mask=[True])]
    got=DataCollator(pad_token_id=0)(items)
    assert got['cpt_boundary_mask'].tolist()==[[False,True,False],[True,False,False]]
    with pytest.raises(ValueError):DataCollator(pad_token_id=0)([items[0],dict(input_ids=[1])])
