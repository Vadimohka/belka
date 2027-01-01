"""Pure R1 interfaces. SHA identity is not authorization."""
import json, math, re
from hashlib import sha256
from pack import Spec, Record


def digest(obj):
    return sha256(json.dumps(obj,sort_keys=True,allow_nan=False,
                             separators=(',',':')).encode()).hexdigest()


def bind(profile, manifest, stage, epoch, pins):
    if stage not in ('base','quality','sft') or type(epoch) is not int or epoch < 0:
        raise ValueError('bad stage/epoch')
    cfg=profile['tokenizer']
    if (digest(manifest)!=cfg['manifest_sha256'] or manifest['vocab']!=cfg['vocab']
        or manifest['algorithm']!=cfg['candidate'] or manifest['template']!=cfg['template']
        or manifest['fit_split']!='train' or manifest['data']!=profile['data_lock']
        or set(manifest['ids'])!=set(cfg['specials'])):
        raise ValueError('tokenizer mismatch')
    required={'runtime','model','order','view','bytes','backend','optimizer','schedule','parent'}
    if stage=='sft':
        required.update(('sft','render'))
    if set(pins)!=required or any(not re.fullmatch('[a-f0-9]{64}',s) for s in
        [*pins.values(),manifest['artifact'],manifest['data']]):
        raise ValueError('missing lock')
    ids=manifest['ids']
    return Spec(digest([profile,manifest,stage,epoch,pins]),profile['model']['context'],
                profile[stage]['micro_positions'],cfg['vocab'],ids['bos'],ids['eos'],
                ids['pad'],ids['assistant'],'sft' if stage=='sft' else 'base',
                tuple(ids[k] for k in ('system','user','eot')))


def dialogue(ids, history, answer):
    """history = optional system then user (assistant user)*. Plain token IDs."""
    def ordinary(seq):
        if not seq or any(type(i) is not int or i in ids.values() for i in seq):
            raise ValueError('empty field or control injection')
        return list(seq)
    t=[ids['bos']]
    need='user'
    for i,(role,text) in enumerate(history):
        if role=='system' and i==0:
            pass
        elif role==need:
            need='assistant' if role=='user' else 'user'
        else:
            raise ValueError('role order')
        t.extend([ids[role],*ordinary(text),ids['eot']])
    if need!='assistant':
        raise ValueError('missing user')
    t.append(ids['assistant'])
    return Record(tuple(t+ordinary(answer)+[ids['eos']]),len(t))


def rate(stage, after, total):
    if not 0 < after <= total:
        raise ValueError('target horizon')
    x=after/total
    w,lo=stage['warmup_frac'],stage['min_frac']
    return stage['peak_lr']*(x/w if x<w else lo+(1-lo)*(1+math.cos(math.pi*(x-w)/(1-w)))/2)
