"""Resolve a disabled comparison candidate from a verified tokenizer and measured census."""
from pathlib import Path
from tok_inputs import D,be,digest,plan,require
from scale import check_shape
from measured_budget import put

def resolve():
    audit=plan.read(D/'audit.json')
    data=plan.read(D/'data.json')
    measured=plan.read(D/'census.json')
    proof=plan.read(D/'verified.json')
    p=plan.read(Path(__file__).with_name('profile.json'))
    require(p['launch'] is False and digest(data)==measured['data']==proof['data'] and
            digest(audit)==data['families'] and proof['overlap_components']==0 and
            plan.sha(D/'decisions.parquet')==data['decisions'],'unconfirmed data')
    p['data_lock']=digest(data)
    p['tokenizer'].update(vocab=32768,manifest_sha256=measured['manifests']['bpe32768'])
    p['model'].update(width=768,layers=16,ffn=2048,heads=12,kv_heads=12)
    target=plan.read(Path(__file__).with_name('target.json'))
    require(target['launch'] is False and target['data_lock'] is None and
            target['tokenizer']['manifest_sha256'] is None,'unsafe public target')
    target['data_lock']=p['data_lock']
    target['tokenizer']['manifest_sha256']=p['tokenizer']['manifest_sha256']
    require(target==p,'target drift')
    plan.validate_profile(p)
    name='v21-be/bpe32768'
    tok=be.load(plan.tokenizer_location(name),p)
    require(tok.manifest['decisions']==data['decisions'],'wrong fit')
    counts=measured['totals']
    u=counts['bpe32768']+counts['docs']
    shape=check_shape(p,u)
    request=dict(tokenizer=name,profile=p,data=data,runtime=plan.runtime(),admission='v21-be')
    spec=plan.locked_spec(request,tok,'base',0,'0'*64,'preparation')
    require(spec.vocab==p['tokenizer']['vocab'] and shape['params']==138437376,'incompatible')
    out=dict(**request,census_sha=plan.sha(D/'census.json'),targets=u,params=shape['params'],
             status='comparison candidate only',authorizes_model=False)
    put('candidate.json',out)
    print(out['runtime'],shape)
if __name__=='__main__':resolve()
