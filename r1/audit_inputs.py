"""Read-only pins, index metadata, carrier footers and digests only. Never read text columns."""
import refs, sft_gate
from collections import Counter
import pyarrow.parquet as pq
from pathlib import Path
from plan import sha, require

def audit():
    for path,expected in refs.POLICY.items():
        require(sha(refs.ROOT/path)==expected,'changed '+path)
    print('policy pins OK',flush=True)
    for name,pin in sft_gate.PINS.items():
        require(sha(sft_gate.ROOT/name)==pin,'SFT '+name)
    selected=sft_gate.train_refs()
    print('SFT metadata',len(selected),flush=True)
    from sft_view import REGISTRY,REG_SHA
    require(sha(REGISTRY)==REG_SHA,'registry pin')
    fields=set(pq.ParquetFile(REGISTRY).schema_arrow.names)
    require({'prompt','answer','id','origin','prompt_sha','answer_sha','group_id','source','split','audience'}<=fields,'registry schema')
    import importlib.util
    mod=importlib.util.spec_from_file_location('sft21.reader',sft_gate.ROOT/'reader.py')
    reader=importlib.util.module_from_spec(mod)
    mod.loader.exec_module(reader)
    validation=reader.refs('belka','union','validation').to_pylist()
    chosen={x['id']:x for x in selected+validation}
    # Only route metadata. Do not fetch prompts, answers, tokens or their hashes.
    fields=['id','source','group_id','origin','split','audience']
    data=pq.read_table(REGISTRY,columns=fields,filters=[('id','in',list(chosen))],
                       use_threads=False).to_pylist()
    require(len(data)==len(chosen)==6443,'registry coverage')
    for row in data:
        r=chosen.pop(row['id'])
        require(row['audience'] in ('both','belka') and all(row[x]==r[x] for x in fields[:-1]),
                'mismatched route')
    groups=[set(x['group_id'] for x in rows) for rows in (selected,validation)]
    require(groups[0].isdisjoint(groups[1]),'SFT leakage')
    print('SFT rows and families',len(selected),len(validation),list(map(len,groups)),flush=True)
    files=refs.files()
    print('registries OK',len(files),flush=True)
    dist=Counter()
    pos=Counter()
    seen=set()
    for r in refs.rows(refs.ROOT/refs.INDEX):
        valid=refs.accepted(r)
        k=bytes.fromhex(r['sha'])
        require(k not in seen,'duplicate SHA')
        seen.add(k)
        dist[r['mask']]+=1
        if not valid:
            continue
        name=r['file']
        require(name in files and pos[name]==r['pos'],'carrier order or missing file')
        pos[name]+=1
    require(dist==refs.COUNTS,'masks')
    print('index',dict(dist),len(pos),'BE carriers',flush=True)
    for name,n in pos.items():
        pinned,size=files[name]
        path=(refs.ROOT/name).resolve(strict=True)
        require(path.parent in refs.ROOTS and 'ru21-' not in path.name,'unexpected carrier root')
        require(n==size and sha(path)==pinned,'carrier mismatch')
        f=pq.ParquetFile(path)
        require(f.metadata.num_rows==n and {'source','text','sha'}<=set(f.schema_arrow.names),'footer')
    print('All BE carrier SHA and footers OK',flush=True)
if __name__=='__main__':
    audit()
