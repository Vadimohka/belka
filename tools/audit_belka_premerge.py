"""Offline BELKA audit. Reads only the supplied corpus and training SFT, emits counts."""
import collections
import hashlib
import json
import multiprocessing as mp
import re
import sys
import unicodedata
from pathlib import Path

import pyarrow.parquet as pq

WORDS = re.compile(r'\w+')
EMAIL = re.compile(r'[\w.+-]+@[\w-]+(?:\.[\w-]+)+')
HTML = re.compile(r'<(?:div|script|iframe|form|input|img|br|span|a|html|body|style)(?:\s[^<>]{0,300})?/?>',re.I)
TEMPLATE = re.compile(r'\{\{[^{}\n]{1,250}\}\}')
COUNTER = collections.Counter
VAL = {}
SFT = set()


def normalized(text):
    return ' '.join(WORDS.findall(unicodedata.normalize('NFC',text).lower()))


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def fingerprint(text):
    if len(text)>=512:
        yield 'prefix',digest(text[:512])
        yield 'suffix',digest(text[-512:])


def metrics(text, norm):
    be = text.count('і')+text.count('ў')+text.count('І')+text.count('Ў')
    ru = text.count('и')+text.count('И')+text.count('щ')+text.count('Щ')
    return dict(rows=1,chars=len(text),short100=int(len(text)<100),
                replacement=int('\ufffd' in text),nul=int('\0' in text),
                no_i_shortu=int(be==0),ru_signal=int(ru>=10 and ru>be),
                email=int('@' in text and EMAIL.search(text) is not None),
                html=int('<' in text and HTML.search(text) is not None),
                braces=int('{{' in text),template=int('{{' in text and TEMPLATE.search(text) is not None),
                cookie=int('cookie' in norm),empty=int(not norm))


def shard(job):
    root,entry=job
    path=root/entry['path']
    if hashlib.sha256(path.read_bytes()).hexdigest()!=entry['sha256']:
        raise ValueError(path.name)
    counts=collections.defaultdict(COUNTER)
    val_rows=set()
    n=0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=512,
            columns=['text','source','chars','group_id','content_sha256']):
        for text,src,length,group,sha in zip(*(col.to_pylist() for col in batch.columns)):
            n+=1
            norm=normalized(text)
            if len(text)!=length or digest(norm)!=sha or not group or not src:
                raise ValueError((path.name,n))
            c=counts[src]
            c.update(metrics(text,norm))
            if sha in SFT:
                c['sft_exact']+=1
            hits=set()
            for key in fingerprint(norm):
                if entry['split']=='val':
                    VAL.setdefault(key,set()).add(sha)
                elif key in VAL:
                    c[key[0]]+=1
                    hits.update(VAL[key])
            if hits:
                c['either_edge']+=1
                val_rows.update(hits)
                if len(norm)>=1024 and VAL.get(('prefix',digest(norm[:512])),set()) & VAL.get(('suffix',digest(norm[-512:])),set()):
                    c['both_edges']+=1
    if n!=entry['rows']:
        raise ValueError('row mismatch')
    return dict(counts),val_rows


def sft_summary(root):
    prompts=[];summary={}
    for split,suffix in [('train',''),('val','_val')]:
        path=root/'sft'/('identity_conversations'+suffix+'.jsonl')
        m=json.loads((root/'sft/SFT_BUILD_MANIFEST.json').read_bytes())
        if hashlib.sha256(path.read_bytes()).hexdigest()!=m['files'][path.name]:
            raise ValueError('SFT digest')
        users=[];answers=[]
        for line in path.read_text().splitlines():
            chat=json.loads(line)
            if [x['role'] for x in chat]!=['user','assistant']:
                raise ValueError('unexpected dialogue')
            users.append(normalized(chat[0]['content']))
            answers.append(normalized(chat[1]['content']))
        SFT.update(map(digest,users))
        prompts.append(set(users))
        summary[split]=dict(rows=len(users),unique_prompts=len(set(users)),unique_answers=len(set(answers)),
                            belka_answers=sum('белка' in x or 'belka' in x for x in answers))
    summary['shared_prompts']=len(set.intersection(*prompts))
    return summary


def main(root,workers):
    import duckdb
    c=root/'corpus'
    meta=json.loads((c/'H200_CORPUS_MANIFEST.json').read_bytes())
    totals={'train':collections.defaultdict(COUNTER),'val':collections.defaultdict(COUNTER)}
    touched=set()
    summary=sft_summary(root)
    files=meta['files']
    if {x['path'] for x in files}!={p.name for p in c.glob('*.parquet')}:
        raise ValueError('unlisted files')
    for f in files:
        if f['split']=='val':
            counts,_=shard((c,f))
            for s,v in counts.items():
                totals['val'][s].update(v)
    print('validation checked',file=sys.stderr,flush=True)
    with mp.get_context('fork').Pool(workers) as pool:
        for i,(counts,hits) in enumerate(pool.imap_unordered(shard,[(c,f)for f in files if f['split']=='train']),1):
            for s,v in counts.items():
                totals['train'][s].update(v)
            touched.update(hits)
            if i%20==0:
                print(i,'train shards checked',file=sys.stderr,flush=True)
    con=duckdb.connect()
    con.execute("set threads=4;set memory_limit='6GB'")
    con.read_parquet(str(c/'*.parquet'),filename=True).create_view('docs')
    size,unique,groups,pairs=con.execute("""select count(*),count(distinct content_sha256),
        count(distinct group_id),count(distinct (group_id,starts_with(parse_filename(filename),'val_'))) from docs""").fetchone()
    sums={k:sum(v.values(),COUNTER())for k,v in totals.items()}
    for k in sums:
        if sums[k]['rows']!=meta['splits'][k]['rows'] or sums[k]['chars']!=meta['splits'][k]['chars']:
            raise ValueError(k)
    print(json.dumps(dict(fingerprint=meta['corpus_fingerprint'],files=len(files),rows=size,duplicates=size-unique,
        group_count=groups,shared_groups=pairs-groups,validation_with_matching_edge=len(touched),
        sft=summary,summary=sums,by_source=totals),sort_keys=True,indent=2))


if __name__=='__main__':
    main(Path(sys.argv[1]),int(sys.argv[2]) if len(sys.argv)>2 else 4)
