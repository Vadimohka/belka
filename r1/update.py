"""One future optimizer update, not a launcher. Input stream is finite."""
import torch
from contract import rate
from decoder import objective


def update(model, optimizer, stream, stage, consumed, horizon, device):
    if not 0 <= consumed < horizon:
        raise ValueError('invalid progress')
    params=list(model.parameters())
    grouped=[p for g in optimizer.param_groups for p in g['params']]
    if (len(grouped)!=len(params) or set(grouped)!=set(params)
        or any(p.dtype!=torch.float32 for p in params)):
        raise ValueError('parameter identity or precision mismatch')
    optimizer.zero_grad(set_to_none=True)
    total=torch.zeros((),device=device,dtype=torch.float64)
    count=0
    while count < stage['batch_targets']:
        batch=next(stream,None)
        if batch is None:
            break
        n=sum(y!=-100 for y in batch['y'])
        if (not n or n!=batch['targets'] or len(batch['x'])>stage['micro_positions']
            or consumed+count+n>horizon):
            raise ValueError('invalid microbatch or horizon')
        x=torch.tensor(batch['x'],dtype=torch.long,device=device)
        y=torch.tensor(batch['y'],dtype=torch.long,device=device)
        with torch.autocast(device_type=device.type,dtype=torch.bfloat16):
            loss=objective(model(x,batch['cu_seqlens']),y)
        value=loss.detach()
        if not torch.isfinite(value):
            raise FloatingPointError('loss')
        loss.backward()
        count+=n
        total+=value
    if not count:
        raise StopIteration
    for p in params:
        if p.grad is None:
            raise ValueError('missing gradient')
        p.grad.div_(count)
    norm=torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True)
    lr=rate(stage,consumed+count,horizon)
    for group in optimizer.param_groups:
        group['lr']=lr
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    ok=[torch.isfinite(t).all().to(device) for p in params
        for t in (p,*optimizer.state[p].values()) if torch.is_tensor(t)]
    if not torch.stack(ok).all().item():
        raise FloatingPointError('discard in-memory update and recover from commit')
    return dict(targets=count,consumed=consumed+count,nll=total.item()/count,lr=lr,norm=norm.item())
