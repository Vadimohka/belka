"""Metadata-only family exclusion, no reading of evaluation questions or training text."""
from pathlib import Path
import sqlite3,json,collections,hashlib,os
import pyarrow.parquet as pq,pyarrow as pa
import refs
from plan import sha,require
from contract import digest
from sft_view import REGISTRY,REG_SHA
C=refs.ROOT.parents[1]
R=C/'releases'
D=Path.home()/'belka-work/v21-be'
evidence={}
def register(p,h=None):
    f=C/p
    got=sha(f)
    require(not h or got==h,'pin '+p)
    evidence[p]=got
    return f
def rows(f,cols):
    for b in pq.ParquetFile(f).iter_batches(32768,columns=cols.split(),use_threads=False):
        yield from zip(*(a.to_pylist() for a in b.columns))
def db(name):
    f=refs.ROOT/'00_registry'/(name+'.db')
    refs.verify(f,refs.DB[name])
    return sqlite3.connect(f.as_uri()+'?mode=ro&immutable=1',uri=True)
def main():
    for path,pin in refs.POLICY.items(): refs.verify(refs.ROOT/path,pin)
    policy=json.loads(register('releases/r1-rights/policy.json').read_bytes())
    require(policy['rights']=='owner_confirmed' and not policy['rights_block'],'rights')
    for f in ('v1.0/README_RU.md','r8/README_RU.md','r5/README_RU.md','v2/AGENTS.md',
              'v2/11_reports/audit.log','v2/rescue/verify.log','v2/aliases/verify.log',
              'v2/additions21/reports/control.log','v2/additions21/reports/check.log','v1.0/gates.log'):
        register('releases/'+f)
    manifest=register('13_manifests/SHA256SUMS',policy['parent_sha256'])
    pins={v:k for k,v in (s.split('  ',1) for s in manifest.read_text().splitlines() if '  ' in s)}
    def check(p):return register(p,pins[p])
    parent={}
    def root(a):
        while a in parent:
            b=parent[a]
            if b in parent:parent[a]=parent[b]
            a=b
        return a
    def connect(a,b):
        a,b=root(a),root(b)
        if a!=b: parent[max(a,b)]=min(a,b)
    blocked=collections.defaultdict(int)
    for f in ('r8/families.txt','r2/checks/extended_review_families.txt','r2/checks/hard_families.txt','r2/checks/new_control_families.txt'):
        for family in register('releases/'+f).read_text().splitlines():blocked[family]|=1
    for f in ('r8/validation_hits.parquet','r8/isolated/excluded.parquet','v1.0/inherited_hits.parquet'):
        for fam,p in rows(register('releases/'+f),'family parent_id'):
            blocked[fam]|=1
            blocked[p]|=1
    for fam,group in rows(register('releases/v2/05_knowledge/sft/registry.parquet',REG_SHA),'family group_id'):
        if fam:blocked[fam]|=2
        if group:blocked[group]|=2
    for s in check('07_facts/groups.tsv').read_text().splitlines():
        p,g=s.split('\t');connect(p,g)
    denied_sha=set()
    for i,h in rows(check('12_quarantine/strict.parquet'),'id sha'):
        blocked[i]|=4
        denied_sha.add(h)
    word_denied=set(register('releases/r8/trial/valwords.txt').read_text().splitlines())
    require(len(word_denied)==963686,'word exclusion')
    alias_ids=set()
    dbs={k:db(k) for k in refs.DB}
    aliases={}
    for k,d in dbs.items():
        for n,p,g in d.execute('select n,parent,g from aliases'):
            require(g in ('giprosvyaz','vadim','bnkorpus'),'alias group')
            alias_ids.add(p)
            aliases.setdefault((k,n),[]).append((p,g))
    count=0; raw_counts=collections.Counter()
    offsets=check('05_deduplicated/offsets.tsv')
    splits=['09_splits/'+Path(s.split()[1]).name for s in offsets.read_text().splitlines() if len(s.split())==2 and s.split()[1].startswith('04_quality/')]
    require(len(set(splits))==len(splits)==218,'offsets')
    for f in splits:
        for i,prev,split,fam,h in rows(check(f),'id previous_split split family sha'):
            count+=1
            raw_counts[split]+=1
            if i!=fam:
                connect(i,fam)
            if split=='validation' or prev in ('val','validation','test'):
                blocked[fam]|=8
                denied_sha.add(h)
    require(count==3670097,'R1 registry')
    print('metadata',count,raw_counts,len(aliases),flush=True)
    records=[]; norm_map={}; seen=set(); counters=collections.Counter()
    ref_iter=refs.rows(refs.ROOT/refs.INDEX)
    def allowed():
        for ref in ref_iter:
            if refs.accepted(ref): yield ref
    it=allowed()
    for k,d in dbs.items():
        for n,i,h,w,file,pos,p,g,fam,source in d.execute("select n,id,sha,norm,file,pos,parent,g,family,source from objects where g!='ru_rb' order by n"):
            r=next(it)
            require((h,file,pos,g)==(r['sha'],r['file'],r['pos'],r['upstream']),'origin mismatch')
            require(p and fam and w and h not in seen and 'ru_rb' not in source,'missing provenance')
            seen.add(h)
            mask=1 if g=='giprosvyaz' else 2
            connect(p,fam)
            for other,grp in aliases.get((k,n),[]):
                connect(p,other);mask|=1 if grp=='giprosvyaz' else 2
            require(mask==r['mask'],'mask')
            first=norm_map.setdefault(w,p)
            if first!=p:connect(p,first)
            if h in denied_sha or w in word_denied:blocked[p]|=16
            if i in blocked: connect(i,p)
            records.append((h,p,mask))
            counters[k]+=1
        print('checked',k,counters[k],flush=True)
    require(next(it,None)==None and len(records)==2967657,'incomplete refs')
    del norm_map,seen,denied_sha,word_denied
    hits=collections.defaultdict(int)
    for f,x in blocked.items():hits[root(f)]|=x
    splits={};stats=collections.Counter();reason=collections.Counter()
    out=D/'decisions.parquet'
    tmp=D/'decisions.partial'
    schema=pa.schema([('sha',pa.string()),('refs_sha',pa.string()),('component',pa.string()),('split',pa.string()),('clear',pa.bool_())])
    with pq.ParquetWriter(tmp,schema,compression='zstd') as writer:
        buf=[]
        for h,p,m in records:
            f=root(p)
            if f not in splits:
                component=digest(['be-component-v1',f])
                split='blocked' if f in hits else ('validation' if int(component[:16],16)%100==0 else 'train')
                splits[f]=(component,split)
            component,split=splits[f]
            stats[split]+=1;stats[split+'_'+str(m)]+=1
            if split=='blocked':
                for bit,label in [(1,'guard'),(2,'sft'),(4,'quarantine'),(8,'prior_validation'),(16,'hash_or_words')]:
                    if hits[f]&bit:reason[label]+=1
            buf.append((h,refs.PIN,component,split,split!='blocked'))
            if len(buf)>=65536:
                writer.write_table(pa.Table.from_arrays(list(zip(*buf)),schema=schema));buf=[]
        if buf:writer.write_table(pa.Table.from_arrays(list(zip(*buf)),schema=schema))
    print('decisions',stats,reason,flush=True)
    require(stats['train']>0 and stats['validation']>0,'empty split')
    inventory=refs.files()
    refs.audit(refs.permitted(refs.rows(refs.ROOT/refs.INDEX),refs.rows(tmp)),inventory)
    require(not out.exists(),'already published')
    tmp.rename(out)
    info=dict(stats=stats,reason_overlapping=reason,components=collections.Counter(s for c,s in splits.values()),
              evidence=evidence,db=refs.DB,policy=refs.POLICY,method=sha(Path(__file__)))
    data=dict(refs=refs.PIN,recipe='union',decisions=sha(out),rights=evidence['releases/r1-rights/policy.json'],
              controls=digest(evidence),families=digest(info),excluded=['ru_rb','derived_ru_rb','quarantine','control'],overlaps=0)
    (D/'audit.json').write_text(json.dumps(info,indent=2))
    (D/'data.json').write_text(json.dumps(data,indent=2))
    print('checked',info['components'],data,flush=True)
if __name__=='__main__':main()
