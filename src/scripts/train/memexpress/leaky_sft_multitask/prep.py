"""Filter whole examples, fix a six-source mixture, and audit every boundary sidecar."""
import collections, concurrent.futures, hashlib, json, os, re
from pathlib import Path
from dataclasses import replace
import numpy as np
from transformers import AutoTokenizer
from common import ROOT, RATIOS, BASE_CHECKPOINT
from olmo_core.data import TokenizerConfig
from olmo_core.data.multitask_boundaries import boundary_token_indices
from olmo_core.data.composable import NumpyDocumentSourceConfig, MixingDocumentSourceConfig, MixingDocumentSourceSpecConfig, PackingInstanceSourceConfig, LongDocStrategy

SEQ=32768
RAW='/weka/oe-training-default/ai2-llm/checkpoints/prasanns/xlong5_2k256k_qwen35/shards_full'

def digest(ids):return hashlib.sha256(np.asarray(ids,dtype=np.uint32).tobytes()).hexdigest()

def filter_task(task):
    source=Path(RAW)/(task+'_train') if task!='dolci' else Path('/weka/oe-training-default/amandab/dolci-instruct-sft/qwen35')
    dest=Path(ROOT)/'filtered'/task;dest.mkdir(parents=True,exist_ok=False)
    tok=AutoTokenizer.from_pretrained('Qwen/Qwen3.5-0.8B',use_fast=True) if task!='dolci' else None
    docmeta={};counts=collections.Counter();samples=[]
    with (dest/'token_ids_part_000.npy').open('wb') as out,(dest/'labels_mask_000.npy').open('wb') as masks:
        paths=sorted(source.glob('token_ids_part_*.npy'));maskpaths=sorted(source.glob('labels_mask_*.npy'))
        assert paths and len(paths)==len(maskpaths),(str(source),len(paths),len(maskpaths))
        for path,maskpath in zip(paths,maskpaths):
            assert re.search(r'(\d+)\.npy$',path.name)[1]==re.search(r'(\d+)\.npy$',maskpath.name)[1]
            ids=np.memmap(path,dtype=np.uint32,mode='r');labels=np.memmap(maskpath,dtype=np.bool_,mode='r');assert len(ids)==len(labels)
            start=0
            for end in np.flatnonzero(ids==248044)+1:
                end=int(end);length=end-start;group='retained' if length<=SEQ else 'excluded'
                counts[group+'_examples']+=1;counts[group+'_tokens']+=length
                if length<=SEQ:
                    doc=ids[start:end];lm=labels[start:end];assert lm.any()
                    indices=boundary_token_indices(doc.tolist(),lm.tolist(),task,tok)
                    key=digest(doc);value=(task,indices,int(lm.sum()))
                    if key in docmeta:assert docmeta[key]==value
                    docmeta[key]=value
                    out.write(doc.tobytes());masks.write(lm.tobytes());counts['output_tokens']+=int(lm.sum());counts['boundary_tokens']+=len(indices)
                    if len(samples)<3 and task!='dolci':
                        text=tok.decode(doc.tolist(),skip_special_tokens=False);samples.append(dict(length=length,boundaries=len(indices),head=text[:1600],tail=text[-500:]))
                start=end
                if counts['retained_examples'] and counts['retained_examples']%5000==0:print(task,'retained',counts['retained_examples'],flush=True)
            assert start==len(ids),(str(path),'unterminated source document')
    assert counts['retained_examples']>0
    metadata=(source/'metadata.json').read_bytes();report=dict(source=str(source),source_metadata=json.loads(metadata),metadata_sha256=hashlib.sha256(metadata).hexdigest(),counts=dict(counts),samples=samples)
    (dest/'audit.json').write_text(json.dumps(report,indent=2));print(task,dict(counts),flush=True)
    return task,docmeta,report

def main():
    root=Path(ROOT);root.mkdir(parents=True,exist_ok=False)
    assert (Path(BASE_CHECKPOINT)/'.metadata').is_file()
    # Bound the parallel tokenizers to avoid CPU oversubscription.
    os.environ['TOKENIZERS_PARALLELISM']='false'
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as pool: results=list(pool.map(filter_task,RATIOS))
    docs={};reports={}
    for task,mapping,report in results:
        reports[task]=report
        for key,value in mapping.items():
            if key in docs:assert docs[key]==value, 'Ambiguous source identity'
            docs[key]=value
    tokenizer=replace(TokenizerConfig.qwen3_5(),bos_token_id=None)
    specs=[]
    for task,ratio in RATIOS.items():
        path=root/'filtered'/task
        source=NumpyDocumentSourceConfig(source_paths=[str(path/'token_ids_part_000.npy')],label_mask_paths=[str(path/'labels_mask_000.npy')],tokenizer=tokenizer,label=task)
        specs.append(MixingDocumentSourceSpecConfig(source=source,ratio=ratio,max_repetition_factor=8.,label=task))
    # One epoch of a fixed stream: total task tokens / .75, with source resampling
    # to realize canonical task weights, rather than letting Dolci size set budget.
    target=int(sum(v['counts']['retained_tokens'] for k,v in reports.items() if k!='dolci')/.75)
    mixed=MixingDocumentSourceConfig(source_specs=specs,seed=34521,num_tokens=target,label='six-source')
    packed=PackingInstanceSourceConfig(sources=[mixed],sequence_length=SEQ,tokenizer=tokenizer,long_doc_strategy=LongDocStrategy.exclude,source_group_size=1000000).build(root/'packing-cache')
    dest=root/'packed';dest.mkdir();count=len(packed);assert count>0
    # If odd, reserve a slot to split a multi-example window without dropping data.
    padded_count=count+(count%2)
    arrays={k:np.lib.format.open_memmap(dest/(k+'.npy'),mode='w+',dtype=d,shape=(padded_count,SEQ)) for k,d in [('input_ids',np.uint32),('label_mask',np.bool_),('loss_valid_mask',np.bool_),('cpt_boundary_mask',np.bool_)]}
    realized={k:collections.Counter() for k in RATIOS}
    for i in range(count):
        instance=packed[i];ids=np.asarray(instance['input_ids'],dtype=np.uint32);lm=np.asarray(instance['label_mask'],dtype=np.bool_);valid=np.asarray(instance['loss_valid_mask'],dtype=np.bool_);bound=np.zeros(SEQ,dtype=np.bool_)
        length=int(valid.sum());start=0
        for end in np.flatnonzero(ids[:length]==248044)+1:
            end=int(end);task,indices,output_count=docs[digest(ids[start:end])]
            assert int(lm[start:end].sum())==output_count
            ix=np.asarray(indices,dtype=np.int64)+start;assert not lm[ix].any();bound[ix]=True
            realized[task].update(tokens=end-start,outputs=output_count,boundaries=len(indices),examples=1);start=end
        assert start==length and not (bound&lm).any() and not (bound&~valid).any()
        for k,v in [('input_ids',ids),('label_mask',lm),('loss_valid_mask',valid),('cpt_boundary_mask',bound)]:arrays[k][i]=v
        if i%1000==0:print('packed audit',i,'/',count,flush=True)
    split_window=None
    if padded_count>count:
        for row in range(count-1,-1,-1):
            length=int(arrays['loss_valid_mask'][row].sum())
            ends=np.flatnonzero(arrays['input_ids'][row,:length]==248044)+1
            if len(ends)>=2:
                cut=int(ends[len(ends)//2-1]);split_window=dict(row=row,cut=cut)
                for key,a in arrays.items():
                    second=np.array(a[row,cut:length]);a[count]=248044 if key=='input_ids' else False
                    a[count,:len(second)]=second;a[row,cut:]=248044 if key=='input_ids' else False
                break
        assert split_window is not None,'Cannot make an even stream without dropping examples'
    for a in arrays.values():a.flush()
    total=sum(v['tokens'] for v in realized.values())
    for task,v in realized.items():
        v['fraction']=v['tokens']/total;assert abs(v['fraction']-RATIOS[task])<.002,(task,v)
    hashes={}
    for key in arrays:
        h=hashlib.sha256()
        with (dest/(key+'.npy')).open('rb') as f:
            for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
        hashes[key]=h.hexdigest()
    report=dict(validated=True,sequence_length=SEQ,packed_windows=padded_count,real_windows=padded_count,padding_only_windows=0,split_window=split_window,steps_per_epoch=padded_count//2,seed=34521,target_tokens=target,realized=realized,ratios=RATIOS,source_reports=reports,packed_fingerprint=packed.fingerprint,sha256=hashes,base_checkpoint=BASE_CHECKPOINT)
    (dest/'manifest.json').write_text(json.dumps(report,indent=2));Path('/results/manifest.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='source_reports'},indent=2),flush=True)

if __name__=='__main__':main()
