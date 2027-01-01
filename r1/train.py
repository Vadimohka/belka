"""Offline one-stage trainer. No fall-through from pretraining to SFT."""
import math, os, fcntl, sys, signal, statistics, time
from contextlib import contextmanager
from plan import tokenizer_location, authorize, location, require, sha, read, locked_spec, hexid, validate_profile
from contract import digest
from scale import check_shape


@contextmanager
def exclusive(root):
    root.mkdir(exist_ok=True,mode=0o700)
    with (root/'writer.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def order(rows,seed,epoch):
    import numpy as np
    # Finite shuffle, no replacement. Stable dtype and generator pinned in runtime.
    return np.random.Generator(np.random.PCG64([seed,epoch])).permutation(len(rows))


def select(state,dev,stage):
    require(stage in ('base','sft') and all(type(dev[k]) in (float,int) and
            math.isfinite(dev[k]) and dev[k]>=0 for k in ('macro','bpb')), 'invalid score')
    key=[dev['macro'],dev['bpb'],state['step']]
    better=state['best'] is None or key<state['best']
    if better:
        state['best']=key
    if state['anchor'] is None or key[0]<=state['anchor']*.998:
        state.update(anchor=key[0],patience=0)
    elif stage=='base':
        state['patience']+=1
    return better


def verify_resume_cursor(rows, spec, seed, state):
    """Check consumed labels independently of restored model and optimizer."""
    from pack import Packs
    from evaluate import Subset
    epoch=state['epoch']
    consumed=state['consumed']-epoch*rows.targets
    if state['cursor'] is None:
        require(consumed==0,'missing cursor')
        return
    indices=order(rows,seed,epoch)
    stream=Packs(Subset(rows,indices),spec,state['cursor'])
    require(stream.index<len(rows) and consumed>0,'noncanonical cursor')
    expected=sum(rows.target_count(int(i)) for i in indices[:stream.index])+stream.offset
    require(expected==consumed,'cursor and target count disagree')


def stability(state, result, after_warmup, clip):
    require(all(math.isfinite(result[k]) and result[k]>=0 for k in ('nll','norm')),
            'nonfinite or negative statistics')
    losses=state['losses']
    high=len(losses)==100 and result['nll']>2*statistics.median(losses)
    state['spikes']=state['spikes']+1 if high else 0
    state['losses']=(losses+[result['nll']])[-100:]
    if after_warmup:
        state['clipped']=(state['clipped']+[result['norm']>clip])[-200:]
    require(state['spikes']<3 and (len(state['clipped'])<200 or sum(state['clipped'])<=100),
            'instability, discard step')


def run(r,resume):
    import random, numpy as np, torch
    from be_tokenizer import load
    from decoder import Decoder, groups
    from pack import Packs
    from view import open_split
    from evaluate import evaluate, Subset
    from update import update
    import checkpoint
    stage=r['stage']
    p=r['profile']
    require(stage in ('base','sft') and r['action']==('resume-' if resume else '')+stage,
            'stage mismatch')
    cfg=p[stage]
    opt=p['optimizer']
    validate_profile(p)
    require(p['launch'] is True,'disabled')
    tok=load(tokenizer_location(r['tokenizer']),p)
    require(tok.manifest['decisions']==r['data']['decisions'],'tokenizer admission changed')
    v=location(r['view'])
    require(sha(v/'view.json')==hexid(r['view_sha']),'view changed')
    meta=read(v/'view.json')
    require(read(v/'binding.json')==dict(view=r['view_sha'],stage=stage,data=p['data_lock'],
        tokenizer=digest(tok.manifest),sft=r.get('sft_sha') if stage=='sft' else None,
        runtime=r['runtime']),'unbound prepared view')
    require(meta['data_sha']==p['data_lock'] and meta['recipe']==p['recipe']
            and meta['tokenizer_sha']==digest(tok.manifest) and meta['spec']['stage']==stage,
            'incompatible view')
    require(hexid(r['acceptance']['report'])==sha(location(r['evidence'])/'acceptance.json'),
            'missing acceptance report')
    require(read(location(r['evidence'])/'acceptance.json')==
            {k:v for k,v in r['acceptance'].items() if k!='report'},'acceptance mismatch')
    require(all(r['acceptance'].get(k) is True for k in
            ('parity','finite','resume','boundaries','no_contamination','memory_ok')),
            'incomplete technical acceptance')
    require(r['acceptance']['view']==r['view_sha'] and
            r['acceptance']['profile']==digest(p) and r['acceptance']['passed'] is True
            and r['acceptance']['runtime']==r['runtime'],'no acceptance evidence')
    if stage=='sft':
        require(r['acceptance']['sft']==hexid(r['sft_sha']),'SFT approval')
    require(torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported(),'single BF16 device required')
    device=torch.device('cuda',0)
    hw=torch.cuda.get_device_properties(0)
    backend=dict(device=hw.name,sm=hw.multi_processor_count,memory=hw.total_memory,
                 torch=str(torch.__version__),cuda=torch.version.cuda,
                 cudnn=torch.backends.cudnn.version(),attention=p['device']['backend'])
    require('H200' in hw.name and digest(backend)==r['acceptance']['hardware'],'wrong hardware')
    torch.cuda.set_per_process_memory_fraction(p['device']['memory_limit_fraction'],0)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    seed=p['model_seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    def spec(epoch):
        return locked_spec(r,tok,stage,epoch,r['view_sha'],backend)
    train,dev=[open_split(v,s,spec(0),r['view_sha']) for s in ('train','validation')]
    require(not set(train.components).intersection(dev.components),'component leakage')
    horizon=train.targets*cfg['passes']
    shape=check_shape(p,train.targets)
    if stage=='base':
        require(shape['comparison'] or (r['acceptance'].get('scale_exception') is True
                and r['acceptance'].get('purpose')=='comparison'),
                'insufficient census for standard run')
    lock=digest([spec(0).lock,stage,r['run'],horizon,r['acceptance']])
    root=location(r['run'])
    def log(row):
        import json
        with (root/'events.jsonl').open('a') as f:
            print(json.dumps(dict(row,time=time.time(),lock=lock),allow_nan=False),file=f,flush=True)
    with exclusive(root):
        ck=root/'checkpoints'
        require(resume or not ck.exists(),'new run directory required')
        import shutil
        slots=4*(int(shape['params']*14.4)+(64<<20))+(2<<30)
        require(shutil.disk_usage(root).free>=(slots if not resume else (slots-(2<<30))//4+(2<<30)),'insufficient disk headroom')
        model=Decoder(p).to(device)
        require(sum(x.numel() for x in model.parameters())==shape['params'],'parameter census')
        if stage=='sft':
            parent=r['parent']
            base=location(parent['run'])
            require(parent['run']!=r['run'] and base.is_dir(),'missing or reused parent')
            require(r['acceptance']['base_release']==parent['commit'],'unreviewed base')
            with exclusive(base):
                receipt=read(base/'done.json')
                require(receipt==dict(stage='base',lock=parent['lock'],model=digest(p['model']),
                                      tokenizer=digest(tok.manifest),data=p['data_lock']),'base mismatch')
                if not resume:
                    require(checkpoint.load_best(base/'checkpoints',parent['lock'],model)==parent['commit'],
                            'parent changed')
        optimizer=torch.optim.AdamW(groups(model,cfg['decay']),lr=cfg['peak_lr'],
                                   betas=tuple(opt['betas']),eps=opt['eps'],foreach=False)
        state=dict(step=0,epoch=0,consumed=0,cursor=None,best=None,anchor=None,
                   patience=0,next_eval=1,losses=[],clipped=[],spikes=0,done=False)
        if resume:
            saved=checkpoint.restore(ck,lock,model,optimizer)
            require(set(saved)==set(state) and 0<=saved['consumed']<=horizon and
                    0<=saved['epoch']<=cfg['passes'] and
                    saved['consumed']//train.targets==saved['epoch'] and
                    (saved['cursor'] is None)==(saved['consumed']%train.targets==0) and
                    saved['next_eval']==saved['consumed']*10//train.targets+1 and
                    (saved['consumed']<horizon or saved['done']),'corrupt progress')
            verify_resume_cursor(train,spec(saved['epoch']),seed,saved)
            state=saved
        else:
            checkpoint.save(ck,lock,model,optimizer,state)
        log(dict(event='resume' if resume else 'start',shape=shape,horizon=horizon,
                 stage=stage,step=state['step']))
        stopping=[]
        for sig in (signal.SIGTERM,signal.SIGINT):
            signal.signal(sig,lambda *_:stopping.append(True))
        while not state['done']:
            e=state['epoch']
            ordered=Subset(train,order(train,seed,e))
            stream=Packs(ordered,spec(e),state['cursor'])
            while True:
                result=update(model,optimizer,stream,cfg,state['consumed'],horizon,device)
                state.update(step=state['step']+1,consumed=result['consumed'],cursor=stream.state_dict())
                n=state['consumed']
                end=stream.index==len(ordered)
                require(e*train.targets<n<=(e+1)*train.targets and
                        end==(n==(e+1)*train.targets),'pass coverage')
                stability(state,result,n>horizon*cfg['warmup_frac'],opt['clip'])
                log(dict(result,step=state['step'],epoch=e,peak=torch.cuda.max_memory_reserved()))
                due=end or n*10>=state['next_eval']*train.targets
                best=False
                if due:
                    metrics=evaluate(model,dev,spec(e),tok.lengths,device)
                    best=select(state,metrics,stage)
                    state['next_eval']=n*10//train.targets+1
                    log(dict(event='dev',step=state['step'],metrics=metrics,improved=best))
                if end:
                    state.update(epoch=e+1,cursor=None)
                state['done']=n==horizon or (stage=='base' and state['patience']>=cfg['patience'])
                if due or stopping or state['step']%500==0:
                    commit=checkpoint.save(ck,lock,model,optimizer,state,best=best)
                    log(dict(event='commit',step=state['step'],sha=commit,best=best))
                if stopping and not state['done']:
                    return
                if end or state['done']:
                    break
        import json
        path=root/'done.json'
        tmp=root/'done.tmp'
        with tmp.open('w') as f:
            json.dump(dict(stage=stage,lock=lock,model=digest(p['model']),
                           tokenizer=digest(tok.manifest),data=p['data_lock']),f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp,path)
        fd=os.open(root,os.O_DIRECTORY|os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


if __name__=='__main__':
    os.environ.update(HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',WANDB_MODE='disabled',
                      CUBLAS_WORKSPACE_CONFIG=':4096:8')
    action,name=sys.argv[1:]
    require(action in ('base','resume-base','sft','resume-sft'),'select exactly one stage')
    run(authorize(name,action),action.startswith('resume-'))
