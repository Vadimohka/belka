"""Finite internal dev only. No generation. No external clients."""
import math
from collections import defaultdict
import torch
from pack import Packs, IGNORE


class Subset:
    def __init__(self, rows, order):
        self.rows, self.order = rows, order

    def __len__(self):
        return len(self.order)

    def __getitem__(self, i):
        return self.rows[int(self.order[i])]


def totals(loss,y,sizes,eos):
    """Five sufficient statistics. Accepts only flat aligned arrays."""
    if loss.shape!=y.shape or y.ndim!=1 or sizes.ndim!=1 or not y.numel():
        raise ValueError('bad metric shape')
    end=y==eos
    text=(y!=IGNORE)&~end
    if ((y!=IGNORE)&((y<0)|(y>=len(sizes)))).any():
        raise ValueError('bad metric label')
    byte_count=sizes[y.clamp_min(0)]
    if ((byte_count<=0)&text).any() or ((~torch.isfinite(loss)|(loss<0))&(y!=IGNORE)).any():
        raise ValueError('invalid metric')
    return torch.stack([loss[text].double().sum(),byte_count[text].sum(),
                        loss[end].double().sum(),end.sum(),text.sum()])


@torch.no_grad()
def evaluate(model, rows, spec, lengths, device):
    buckets=defaultdict(list)
    for i in range(len(rows)):
        buckets[rows.sources[i]].append(i)
    sizes=torch.tensor(lengths,device=device,dtype=torch.long)
    was=model.training
    model.eval()
    total_bytes=targets=stops=0
    nats=end_loss=0.
    scores={}
    try:
        for source, indices in sorted(buckets.items()):
            sums=torch.zeros(5,device=device,dtype=torch.float64)
            for batch in Packs(Subset(rows,indices),spec):
                y=torch.tensor(batch['y'],device=device)
                x=torch.tensor(batch['x'],device=device)
                with torch.autocast(device_type=device.type,dtype=torch.bfloat16):
                    z=model(x,batch['cu_seqlens'])
                    loss=torch.nn.functional.cross_entropy(z,y,ignore_index=IGNORE,reduction='none')
                sums+=totals(loss,y,sizes,spec.eos)
            a,b,c,d,e=sums.tolist()
            if b<=0 or not math.isfinite(a+c) or d!=len(indices):
                raise ValueError('invalid validation coverage')
            scores[source]=a/(math.log(2)*b)
            nats+=a
            total_bytes+=int(b)
            end_loss+=c
            stops+=int(d)
            targets+=int(d+e)
    finally:
        model.train(was)
    if targets!=rows.targets or total_bytes!=rows.text_bytes or stops!=len(rows):
        raise ValueError('validation census mismatch')
    return dict(bpb=nats/(math.log(2)*total_bytes),macro=sum(scores.values())/len(scores),
                eos_nll=end_loss/stops,by_source=scores,targets=targets,bytes=total_bytes)
