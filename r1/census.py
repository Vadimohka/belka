"""Count all approved train documents exactly once per BPE. No raw text or IDs persisted."""
from compare_tokens import open_tok
from tok_inputs import *
from collections import Counter,defaultdict
import multiprocessing as mp, time
from itertools import islice
def batches():
    src=stream(data,audit,profile)
    while True:
        batch=[]
        for h,m,c,s,t in islice(src,512):
            batch.append((m,s,t))
        if not batch: return
        yield batch

def count(batch):
    result=defaultdict(Counter)
    for m,s,t in batch:
        a=result[m,s];a['docs']+=1
        a['chars']+=len(t)
        raw=t.encode()
        a['bytes']+=len(raw)
        for tag,api in encs.items():
            ids=api.encode_ordinary(t)
            require(api.decode_bytes(ids)==raw,'roundtrip')
            n=len(ids)
            a[tag]+=n
            a[tag+'_long']+=int(n+1>2048)
            q,r=divmod(n+1,2048)
            a[tag+'_pairs']+=q*2048*2049//2+r*(r+1)//2
    return dict(result)

if __name__=='__main__':
    data,audit,profile=load()
    tags=['bpe'+str(v) for v in SIZES]
    while not all((D/tag/'manifest.json').exists() for tag in tags): time.sleep(3)
    encs={};pins={};streams=set()
    for tag in tags:
        tok,info=open_tok(tag,profile,data)
        streams.add(info['stream'])
        pins[tag]=digest(info)
        encs[tag]=tok._enc
    require(len(streams)==1,'different stream')
    totals=Counter()
    groups=defaultdict(Counter)
    sources=defaultdict(Counter)
    print('starting census',flush=True)
    with mp.get_context('fork').Pool(13) as pool:
        for i,b in enumerate(pool.imap_unordered(count,batches())):
            for (m,s),a in b.items():
                totals.update(a);groups[m].update(a);sources[s].update(a)
            if i%500==0:print('counted',totals['docs'],totals['chars'],flush=True)
    require(totals['docs']==audit['stats']['train'],'incomplete')
    for m,v in groups.items():require(v['docs']==audit['stats']['train_'+str(m)],'incomplete mask')
    report=dict(data=profile['data_lock'],manifests=pins,totals=totals,by_mask=groups,by_source=sources)
    (D/'census.json').write_text(json.dumps(report,indent=2))
    print(totals)
