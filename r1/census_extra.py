"""Diagnostic counts on approved train. No model APIs, no persisted token sequences."""
from census import *
import numpy as np
from itertools import islice
def batches():
    src=stream(data,audit,profile)
    while True:
        batch=[t for h,m,c,s,t in islice(src,512)]
        if not batch:return
        yield batch
def count(batch):
    result=Counter(docs=len(batch),chars=sum(map(len,batch)))
    for tag,api in unis.items():
        ids=api.encode(batch,num_threads=1)
        result[tag]=sum(map(len,ids))
        result[tag+'_unk']=sum(a.count(0) for a in ids)
        result[tag+'_long']=sum(len(a)+1>2048 for a in ids)
        result[tag+'_rt']=sum(s!=t for s,t in zip(api.decode(ids,num_threads=1),batch,strict=True))
    a=[i for s in batch for i in enc.encode_ordinary(s)]
    return result,np.bincount(a,minlength=32768)
if __name__=='__main__':
    data,audit,profile=load()
    unis={f'uni{v}':open_tok(f'uni{v}',profile,data)[0] for v in SIZES}
    enc=open_tok('bpe32768',profile,data)[0]._enc
    for api in unis.values():
        x=api.encode(['ў'],num_threads=1)
        require(api.decode(x,num_threads=1)==['ў'],'api mismatch')
    total=Counter()
    freq=np.zeros(32768,dtype='int64')
    with mp.get_context('fork').Pool(14) as pool:
        for i,(r,f) in enumerate(pool.imap_unordered(count,batches())):
            total.update(r);freq+=f
            if i%500==0:print(total['docs'],total['chars'],flush=True)
    truth=plan.read(D/'census.json')['totals']
    require(total['docs']==truth['docs'] and total['chars']==truth['chars'] and
            int(freq.sum())==truth['bpe32768'] and not freq[-7:].any(),'coverage')
    out=dict(counts=total,below={str(k):int((freq[:-7]<k).sum()) for k in (1,10,100,1000)},
             bpe32768=int(freq.sum()),data=profile['data_lock'])
    (D/'extra.json').write_text(json.dumps(out,indent=2))
    print(out)
