"""Re-render only the approved intersection of sft21 and an independent route table."""
from hashlib import sha256
from contract import digest, dialogue
from plan import require, read, sha, hexid
from sft_gate import ROOT, PINS, RECIPES, select
from view import write_view

REGISTRY=ROOT.parent/'05_knowledge'/'sft'/'registry.parquet'
REG_SHA='16ce595aed32ba77ccf92cb56342373071c5beccec57fe9d1e65e88d81e798ac'


def approved(recipe, routes):
    import importlib.util
    for name,pin in PINS.items():
        path=ROOT/name
        require(path.resolve(strict=True)==path and sha(path)==pin,'SFT pin')
    module=importlib.util.spec_from_file_location('sft21.reader',ROOT/'reader.py')
    reader=importlib.util.module_from_spec(module)
    module.loader.exec_module(reader)
    train,val=[reader.refs('belka','union',s).to_pylist() for s in ('train','validation')]
    require((len(train),len(val))==(6295,148),'changed SFT')
    selected=select(train,val,recipe)
    available={r['id']:r for r in selected+val if r['mask'] in RECIPES[recipe]}
    require(set(routes)<=set(available),'unknown or protected SFT id')
    components={}
    seen=set()
    for key,decision in routes.items():
        r=available[key]
        component=hexid(decision['component'])
        require(decision['clear'] is True and decision['split']==r['split']
                and decision['group_id']==r['group_id']
                and components.setdefault(r['group_id'],component)==component
                and decision['origin']==r['origin'],'unconfirmed SFT route')
        require(component not in seen,'multiple exposures of same SFT family')
        seen.add(component)
    return {i:available[i] for i in routes}


def build(dest,spec,tok,recipe,data_sha,path,expected):
    import pyarrow.parquet as pq
    require(path.resolve(strict=True)==path and sha(path)==hexid(expected),'SFT approval')
    evidence=read(path)
    require(evidence['data']==data_sha and evidence['registry']==REG_SHA and
            evidence['cross_split_hits']==0 and evidence['model']=='belka'
            and evidence['recipe']==recipe,'wrong SFT evidence')
    routes=evidence['routes']
    selected=approved(recipe,routes)
    require(sha(REGISTRY)==REG_SHA,'registry changed')
    keys=['id','group_id','source','origin','split','audience','prompt_sha','answer_sha']
    # Resolve approved metadata before requesting any text columns.
    def query(columns):
        return pq.read_table(REGISTRY,columns=columns,
                             filters=[('id','in',list(selected))],use_threads=False).to_pylist()
    require(bool(selected),'empty selection')
    metadata=query(keys)
    require(len(metadata)==len(selected) and {a['id'] for a in metadata}==set(selected),
            'incomplete registry')
    for a in metadata:
        r=selected[a['id']]
        require(all(a[k]==r[k] for k in keys[:5]) and a['audience'] in ('both','belka')
                and a['split'] in ('train','validation'),'registry route')
    texts=query(['id','prompt','answer'])
    require(len(texts)==len(metadata) and {a['id'] for a in texts}==set(selected),'missing pair')
    by_id={a['id']:a for a in texts}
    def rows(split):
        for a in sorted(metadata,key=lambda row:selected[row['id']]['pos']):
            if a['split']!=split:
                continue
            row=by_id[a['id']]
            for field in ('prompt','answer'):
                require(sha256(row[field].encode()).hexdigest()==a[field+'_sha'],'SFT text mismatch')
            rec=dialogue(tok.manifest['ids'],[('user',tok.encode(row['prompt']))],
                         tok.encode(row['answer']))
            yield (rec,a['source'],routes[a['id']]['component'],len(row['answer'].encode()),
                   digest([row['prompt'],row['answer']]))
    return write_view(dest,spec,rows('train'),rows('validation'),recipe=recipe,
                      data_sha=data_sha,tokenizer_sha=digest(tok.manifest))
