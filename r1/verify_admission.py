"""Cross-check held-out components and read-only decision bindings."""
from tok_inputs import *
from collections import Counter
import pyarrow.parquet as pq
def verify():
    data=plan.read(D/'data.json')
    audit=plan.read(D/'audit.json')
    require(digest(audit)==data['families'] and sha(D/'decisions.parquet')==data['decisions'],'lock')
    for f,h in audit['evidence'].items():
        require(sha(refs.ROOT.parents[1]/f)==h,'changed proof')
    status={};counts=Counter();components=Counter();dev=hashlib.sha256()
    for b in pq.ParquetFile(D/'decisions.parquet').iter_batches(32768,use_threads=False):
        for h,pin,c,s,clear in zip(*(x.to_pylist() for x in b.columns)):
            require(pin==refs.PIN and clear==(s!='blocked'),'status')
            group=bytes.fromhex(c)
            if group not in status:
                tag=(be.partition(20270101,c) if s=='train' else s)
                status[group]=s,tag
                components[tag]+=1
            prev,tag=status[group]
            require(prev==s,'leak')
            counts[tag]+=1
            if tag=='dev':dev.update(bytes.fromhex(h))
    require(counts['fit']+counts['dev']==audit['stats']['train'] and sum(counts.values())==2967657,'totals')
    result=dict(documents=counts,components=components,dev_sha=dev.hexdigest(),data=digest(data),
                overlap_components=0,proof_files=len(audit['evidence']))
    (D/'verified.json').write_text(json.dumps(result,indent=2))
    print(result)
if __name__=='__main__':verify()
