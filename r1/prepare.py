"""Independent, explicitly approved CPU-only preparation actions. No training dispatch."""
import json,sys,os
from contract import digest
from plan import location, tokenizer_location, authorize, locked_spec, require
from scale import candidates


def prepare(r):
    import be_tokenizer as be
    from view import build_base
    from plan import read
    p=r['profile']
    action=r['action']
    pin=r['data']['decisions']
    path=location(r['admission'])/'decisions.parquet'
    require(path.resolve()==path and p['launch'] is False,'preparation only')
    if action=='fit':
        return dict(manifest=digest(be.fit(location(r['tokenizer']),p,path,pin)))
    tok=be.load(tokenizer_location(r['tokenizer']),p)
    require(tok.manifest['decisions']==pin,'decision mismatch')
    if action=='measure':
        return be.metrics(tok,p,path,pin)
    stage={'base-view':'base','sft-view':'sft'}[action]
    dest=location(r['view'])
    spec=locked_spec(r,tok,stage,0,'0'*64,'preparation')
    if stage=='base':
        h=build_base(dest,spec,tok.encode,path,decisions_sha=pin,
                     validation_sha=r['validation_sha'],recipe=p['recipe'],
                     data_sha=p['data_lock'],tokenizer_sha=digest(tok.manifest))
    else:
        import sft_view
        h=sft_view.build(dest,spec,tok,p['recipe'],p['data_lock'],
                         location(r['admission'])/'sft.json',r['sft_sha'])
    binding=dict(view=h,stage=stage,data=p['data_lock'],tokenizer=digest(tok.manifest),
                 sft=r.get('sft_sha') if stage=='sft' else None,runtime=r['runtime'])
    with (dest/'binding.json').open('x') as out:
        json.dump(binding,out,sort_keys=True)
        out.flush()
        os.fsync(out.fileno())
    stats=read(dest/'view.json')['splits']
    report=dict(view_sha=h,splits=stats)
    if stage=='base':
        report['comparison']=list(candidates(stats['train']['targets'],spec.vocab,p['base']['passes']))
    return report


if __name__=='__main__':
    os.environ['CUDA_VISIBLE_DEVICES']=''
    action,name=sys.argv[1:]
    require(action in ('fit','measure','base-view','sft-view'),'preparation action required')
    print(json.dumps(prepare(authorize(name,action)),allow_nan=False))
