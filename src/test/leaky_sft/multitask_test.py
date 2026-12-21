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

@pytest.mark.parametrize('alpha',[.1,.3,.5])
def test_prepared_mask_loss_and_gradients_match_explicit_reference(alpha):
    import copy
    import torch.nn.functional as F
    from integration_test import make_model
    from olmo_core.optim import AdamWConfig
    from olmo_core.train.train_module.transformer import TransformerTrainModuleConfig
    torch.manual_seed(71)
    module=TransformerTrainModuleConfig(rank_microbatch_size=8,max_sequence_length=8,
        optim=AdamWConfig(),additive_leaky_sft_alpha=alpha,cpt_boundary_mask=True).build(make_model(),device=torch.device('cpu'))
    ref=copy.deepcopy(module.model)
    ids=torch.arange(1,17).reshape(2,8);output=torch.zeros_like(ids,dtype=torch.bool);output[0,-2:]=True;output[1,-4:]=True
    boundaries=torch.zeros_like(output);boundaries[:,2]=True
    labels=torch.cat([ids[:,1:],torch.full_like(ids[:,:1],-100)],1)
    shifted=torch.cat([output[:,1:],torch.zeros_like(output[:,:1])],1)
    valid=mask_cpt_boundaries(labels,shifted,boundaries)!=-100
    ce=F.cross_entropy(ref(ids).flatten(0,1).float(),labels.flatten(),reduction='none').view_as(labels)
    expected=ce[shifted].mean()+alpha*ce[valid].mean();expected.backward()
    module.record_metric=lambda *a,**kw:None
    module.record_ce_loss=lambda *a,**kw:None
    module.train_batch(dict(input_ids=ids,label_mask=output,loss_valid_mask=torch.ones_like(output),cpt_boundary_mask=boundaries))
    for p,q in zip(module.model.parameters(),ref.parameters()):torch.testing.assert_close(p.grad,q.grad,rtol=2e-5,atol=2e-6)

def test_prepared_sidecar_survives_real_loader(tmp_path):
    import json
    from dataclasses import replace
    from olmo_core.data import TokenizerConfig
    from olmo_core.data.composable import ComposableDataLoaderConfig
    from olmo_core.data.composable.prepared_sft_instance_source import PreparedSFTInstanceSource
    root=tmp_path/'data';root.mkdir()
    ids=np.array([[1,2,248044,3,4,5,248044,248044],[8,9,10,11,12,13,14,248044]],dtype=np.uint32)
    labels=np.zeros((2,8),dtype=np.bool_);labels[:,1]=True
    valid=np.ones_like(labels);valid[0,-1]=False
    boundary=np.zeros_like(labels);boundary[:,4]=True
    for k,a in [('input_ids',ids),('label_mask',labels),('loss_valid_mask',valid),('cpt_boundary_mask',boundary)]:np.save(root/(k+'.npy'),a)
    (root/'manifest.json').write_text(json.dumps(dict(validated=True,sequence_length=8,packed_windows=2)))
    source=PreparedSFTInstanceSource(root,tmp_path/'cache')
    loader=ComposableDataLoaderConfig(tokenizer=replace(TokenizerConfig.qwen3_5(),bos_token_id=None),work_dir=str(tmp_path/'loader'),global_batch_size=16,generate_doc_lengths=True,num_workers=0,seed=34521).build(source)
    loader.reshuffle(epoch=1)
    batch=next(iter(loader))
    assert batch['cpt_boundary_mask'].shape==(2,8)
    assert batch['cpt_boundary_mask'].sum()==2 and batch['cpt_boundary_mask'][:,4].all()
    assert batch['label_mask'].sum()==2
