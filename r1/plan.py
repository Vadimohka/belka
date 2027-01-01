"""One approval per invocation. No implicit defaults for external assets."""
from pathlib import Path
import math, os, json, time, stat, re, sys, importlib.metadata
from hashlib import sha256
from contract import digest, bind
from refs import PIN, masks

HERE=Path(__file__).resolve().parent
WORK=Path('/home/ubuntu/belka-work')
APPROVALS=Path('/home/ubuntu/.belka-approvals')
SRC='be_tokenizer checkpoint contract decoder evaluate pack plan refs scale sft_gate sft_view train update view prepare'.split()


def require(value,msg):
    if not value:
        raise ValueError(msg)


def sha(path):
    with path.open('rb') as f:
        h=sha256()
        for block in iter(lambda:f.read(1048576),b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    def pairs(items):
        if len(dict(items))!=len(items):
            raise ValueError('duplicate key')
        return dict(items)
    def invalid(_):
        raise ValueError('invalid number')
    return json.loads(path.read_bytes(),object_pairs_hook=pairs,parse_constant=invalid)


def hexid(s):
    require(type(s) is str and re.fullmatch('[a-f0-9]{64}',s),'invalid SHA256')
    return s


def location(name):
    require(type(name) is str and re.fullmatch('[a-zA-Z0-9][a-zA-Z0-9_-]{0,95}',name),'bad asset name')
    p=WORK/name
    require(p.resolve()==p,'symlink in work path')
    return p


def tokenizer_location(name):
    """Allow one verified tokenizer generation inside an experiment, never a free-form path."""
    if type(name) is str and '/' in name:
        generation,tag=name.split('/',1)
        require(re.fullmatch(r'bpe(8192|16384|24576|32768)',tag),'unknown tokenizer slot')
        path=location(generation)/tag
        require(path.resolve()==path,'symlink in tokenizer slot')
        return path
    return location(name)


def runtime():
    return digest(dict(code={n:sha(HERE/(n+'.py')) for n in SRC},
                       python=[sys.version,sys.executable],
                       packages={n:importlib.metadata.version(n) for n in
                                 ('torch','numpy','pyarrow','tiktoken','rustbpe','regex')}))


def validate_profile(p):
    from scale import SHAPES
    require(p['schema']=='belka-r1' and p['snapshot']=='v21','snapshot')
    masks(p['recipe'])
    for k in ('seed','model_seed'):
        require(type(p[k]) is int and 0<=p[k]<2**32,'invalid seed')
    m=p['model']
    require(all(type(m[k]) is int for k in ('layers','width','ffn','heads','kv_heads','head_dim','context')),
            'invalid dimensions')
    require((m['layers'],m['width'],m['ffn']) in SHAPES and
            m['width']==m['heads']*64 and m['heads']==m['kv_heads'] and m['head_dim']==64 and
            m['context']==2048 and m['theta']==10000 and m['eps']==1e-6 and m['tied'] is True and
            m['mlp']=='swiglu' and m['qk_rms']=='unit_no_gain' and m['dropout']==0 and
            m['attention']=='full_segment_causal','unsupported decoder')
    require(p['device']['backend'] in ('sdpa_per_segment','torch_varlen') and
            p['device']['count']==1 and p['device']['compile'] is False and
            0<p['device']['memory_limit_fraction']<=.88,'device')
    opt=p['optimizer']
    require(opt['name']=='AdamW' and opt['master']=='fp32' and opt['compute']=='bf16' and
            opt['clip']==1 and len(opt['betas'])==2 and all(0<b<1 for b in opt['betas'])
            and 0<opt['eps']<1,'invalid optimizer')
    require(type(p['base']['patience']) is int and p['base']['patience']>0
            and p['base']['schedule']=='cosine' and p['sft']['ignore']==-100
            and p['sft']['auto'] is False and p['sft']['reset_optimizer'] is True
            and p['quality']['enabled'] is False,'unsupported stages')
    for stage in ('base','sft'):
        cfg=p[stage]
        require(all(type(cfg[k]) is int for k in ('passes','micro_positions','batch_targets'))
                and cfg['passes'] in ((1,2) if stage=='base' else (1,))
                and m['context']<=cfg['micro_positions']<2**31 and cfg['batch_targets']>0
                and 0<cfg['warmup_frac']<1 and 0<cfg['min_frac']<=1
                and 0<cfg['peak_lr']<1 and 0<=cfg['decay']<1,'invalid stage')


def authorize(name, action):
    os.umask(0o077)
    require(action in ('fit','measure','base-view','sft-view','base','sft','resume-base','resume-sft'),
            'unknown action')
    path=location(name)/'request.json'
    require(path.resolve()==path and path.is_file(),'missing request')
    request=read(path)
    require(request['action']==action and request['name']==name,'request mismatch')
    key=digest(request)
    ticket=APPROVALS/key
    for p in (APPROVALS,ticket):
        st=p.lstat()
        require(p.resolve()==p and st.st_uid==os.getuid() and stat.S_IMODE(st.st_mode)&0o077==0,
                'private owner approval required')
    require(ticket.is_file(),'ticket')
    permit=read(ticket)
    require(type(permit['expires']) in (int,float) and math.isfinite(permit['expires']),
            'invalid ticket expiry')
    require(permit['sha']==key and permit['action']==action and
            permit['expires']>time.time() and permit['owner_confirmed'] is True,'no live approval')
    require(request['runtime']==runtime(),'runtime changed')
    profile=request['profile']
    validate_profile(profile)
    training=action in ('base','sft','resume-base','resume-sft')
    require(profile['launch'] is training and (not training or request['stage']==action.removeprefix('resume-')),
            'stage action mismatch')
    data=request['data']
    require(digest(data)==profile['data_lock'] and data['refs']==PIN and
            data['recipe']==profile['recipe'],'unbound data')
    for k in ('decisions','rights','controls','families'):
        hexid(data[k])
    require(type(data['overlaps']) is int,'invalid overlap count')
    require(data['excluded']==['ru_rb','derived_ru_rb','quarantine','control']
            and data['overlaps']==0,'blocked provenance')
    # Atomic one-shot consumption. The trusted owner provisions these files externally.
    used=APPROVALS/(key+'.used')
    require(not used.exists(),'already used')
    os.link(ticket,used)
    ticket.unlink()
    return request


def locked_spec(req,tok,stage,epoch,view_sha,backend):
    p=req['profile']
    pins=dict(runtime=req['runtime'],model=digest(p['model']),
              order=digest(['pcg64-v1',p['model_seed'],epoch]),view=hexid(view_sha),
              bytes=digest(tok.lengths),backend=digest(backend),
              optimizer=digest(p['optimizer']),schedule=digest(p[stage]),
              parent=hexid(req['parent']['commit']) if stage=='sft' else '0'*64)
    if stage=='sft':
        pins.update(sft=hexid(req['sft_sha']),render=digest(p['tokenizer']['template']))
    return bind(p,tok.manifest,stage,epoch,pins)
