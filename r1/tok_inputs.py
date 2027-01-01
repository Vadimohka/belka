"""Private stream from sealed, checked v21 train coordinates. No text persisted."""
from pathlib import Path
import collections,json,hashlib,subprocess,sys
import pyarrow.parquet as pq
import refs, plan, be_tokenizer as be
from contract import digest
from plan import require,sha

D=Path.home()/'belka-work/v21-be'
SIZES=(8192,16384,24576,32768)
def load():
    data=plan.read(D/'data.json')
    audit=plan.read(D/'audit.json')
    require(digest(audit)==data['families'] and audit['method']==sha(Path(__file__).with_name('family_audit.py')) and
            data['controls']==digest(audit['evidence']) and data['refs']==refs.PIN and data['overlaps']==0 and
            data['recipe']=='union' and audit['db']==refs.DB and audit['policy']==refs.POLICY,'admission lock')
    for f,pin in refs.POLICY.items():refs.verify(refs.ROOT/f,pin)
    refs.verify(D/'decisions.parquet',data['decisions'])
    subprocess.run([sys.executable,'-IB','policy_be/check.py'],cwd=refs.ROOT,check=True)
    p=plan.read(Path(__file__).with_name('profile.json'))
    require(p['launch'] is False and p['snapshot']=='v21' and p['recipe']=='union','purpose')
    p['data_lock']=digest(data)
    return data,audit,p

def stream(data,audit,p):
    import csv
    files=refs.files()
    with (refs.ROOT/'policy_be/eligible.tsv').open() as f:
        allowed={r['source'] for r in csv.DictReader(f,delimiter='\t')}
    pairs=refs.permitted(refs.rows(refs.ROOT/refs.INDEX),refs.rows(D/'decisions.parquet'))
    counts=collections.Counter()
    current=None
    for r,d in pairs:
        if d is None or d['split']!='train':continue
        name=r['file']
        if name!=current:
            path=(refs.ROOT/name).resolve(strict=True)
            require(path.parent in refs.ROOTS and 'ru21-' not in path.name,'carrier')
            refs.verify(path,files[name][0])
            carrier=pq.ParquetFile(path)
            require(carrier.metadata.num_rows==files[name][1],'carrier length')
            current=name
            batches=carrier.iter_batches(batch_size=2048,columns=['sha','source','text'],use_threads=False)
            last=-1;end=0
        pos=r['pos']
        require(pos>last,'address')
        last=pos
        while pos>=end:
            start=end
            batch=next(batches)
            end+=batch.num_rows
        ix=pos-start
        s=refs.check_text(r,{k:batch[k][ix].as_py() for k in ('text','source','sha')},allowed)
        counts[r['mask']]+=1
        yield r['sha'],r['mask'],d['component'],batch['source'][ix].as_py(),s
    for m in (1,2,3):require(counts[m]==audit['stats']['train_'+str(m)],'incomplete train')
    refs.verify(D/'decisions.parquet',data['decisions'])

def sample(data,audit,p):
    import heapq
    total=0;limit=100000000
    heap=[];dev=[];chars=n=0
    for h,m,c,src,s in stream(data,audit,p):
        n+=1;chars+=len(s)
        if n%500000==0:print('verified train',n,flush=True)
        if be.partition(p['seed'],c)=='dev':
            dev.append((h,src,s))
            continue
        key=-int(digest([p['seed'],src,h]),16)
        if total>=limit and key<heap[0][0]:continue
        l=min(15000,len(s))
        heapq.heappush(heap,(key,h,src,s,l))
        total+=l
        while total-heap[0][4]>=limit:total-=heapq.heappop(heap)[4]
    samples=[];counts=collections.Counter();sh=hashlib.sha256()
    for key,h,src,s,l in sorted(heap,reverse=True):
        t=be.prefix(s,min(limit,l));limit-=min(limit,l)
        require(t,'empty')
        b=t.encode()
        counts[src]+=len(t)
        sh.update(bytes.fromhex(h)+len(b).to_bytes(8,'big')+b)
        samples.append(t)
    print('sample',n,chars,len(samples),sum(counts.values()),len(dev),flush=True)
    return samples,sh.hexdigest(),dict(counts),dev
