"""One fixed family-held-out split within train. No model or evaluation sets."""
from tok_inputs import *
from fit_batch import spm
import multiprocessing as mp,copy,math,regex
from collections import Counter,defaultdict
from itertools import accumulate
from bisect import bisect_left,bisect_right

def open_tok(tag,profile,data):
    directory=D/tag
    info=plan.read(directory/'manifest.json')
    require(info['vocab']==int(tag[3:]) and info['fit_split']=='train' and
            info['decisions']==data['decisions'] and info['data']==profile['data_lock'],'mismatch')
    if tag.startswith('bpe'):
        p=copy.deepcopy(profile)
        p['tokenizer'].update(vocab=info['vocab'],manifest_sha256=digest(info))
        tok=be.load(directory,p)
        return tok,info
    require(sha(directory/'unigram.model')==info['artifact'],'unigram pin')
    tok=spm().SentencePieceProcessor(model_file=str(directory/'unigram.model'))
    require(tok.vocab_size()==info['vocab']-7,'unexpected vocab')
    return tok,info

def report(tag):
    tok,info=open_tok(tag,profile,data)
    bpe=tag.startswith('bpe')
    lim=info['vocab']-7
    if bpe:
        lengths=tok.lengths
        encode=tok._enc.encode_ordinary
        decode=tok._enc.decode_bytes
    else:
        encode=tok.encode
        decode=lambda ids:tok.decode(ids).encode()
        lengths=[1 if tok.is_byte(i) else len(tok.id_to_piece(i).replace('▁',' ').encode()) for i in range(lim)]
    stats=Counter();hist=Counter();by=defaultdict(Counter);forms=defaultdict(Counter)
    flags=Counter();freq=Counter()
    for s in (*be.VECTORS,'слова▁слова','\x00','пад’езд\n\n  2027','сьвет і ўлада'):
        try:
            a=encode(s)
            if decode(a)!=s.encode() or (not bpe and 0 in a):stats['probe_errors']+=1
        except Exception:stats['probe_errors']+=1
    for h,src,s in dev:
        ids=encode(s);raw=s.encode();n=len(ids)
        if decode(ids)!=raw:stats['roundtrip_errors']+=1
        if not bpe:stats['unk']+=ids.count(0)
        require(n and max(ids)<lim,'control injection')
        freq.update(ids)
        a=Counter(documents=1,chars=len(s),tokens=n,bytes=len(raw),over2048=int(n+1>2048))
        stats.update(a);by[src].update(a)
        if int(h[:8],16)%5:continue
        off=list(accumulate(lengths[i] for i in ids))
        if off[-1]!=len(raw):stats['unmapped']+=1;continue
        bounds=list(accumulate((len(c.encode()) for c in s),initial=0))
        for match in pattern.finditer(s):
            word=match.group(); form=word.casefold()
            parts=bisect_left(off,bounds[match.end()])-bisect_right(off,bounds[match.start()])+1
            hist[parts]+=1
            for key,yes in (('all',True),('u','ў' in form),('apostrophe',any(c in form for c in "'ʼ’")),
                            ('stress','\u0301' in word),('soft_cluster',soft.search(form)),('latin',latin.search(form)),
                            ('long',len(word)>=12),('capital',word[0].isupper()),('digits',word[0].isdigit())):
                if yes:
                    forms[key]['words']+=1;forms[key]['pieces']+=parts
    out=dict(tag=tag,stream=info['stream'],dev_sha=dev_sha,manifest=digest(info),stats=stats,
             bytes_per_token=stats['bytes']/stats['tokens'],tokens_per_char=stats['tokens']/stats['chars'],
             by_source=by,features={k:dict(v,mean=v['pieces']/v['words']) for k,v in forms.items()},
             p95=be.percentile(hist,95),p99=be.percentile(hist,99),unused_dev=lim-len(freq))
    (D/(tag+'.metrics.json')).write_text(json.dumps(out,indent=2))
    print(tag,stats,round(out['bytes_per_token'],4),flush=True)
    return out['stream']

if __name__=='__main__':
    data,audit,profile=load()
    dev=[];sh=hashlib.sha256()
    for h,m,c,src,s in stream(data,audit,profile):
        if be.partition(profile['seed'],c)=='dev':
            dev.append((h,src,s));sh.update(bytes.fromhex(h))
    dev_sha=sh.hexdigest()
    print('dev',len(dev),dev_sha,flush=True)
    pattern=regex.compile(be.WORD+r'|\p{N}+')
    soft=regex.compile(r'[сзцн]ь[вбпмлцдст]')
    latin=regex.compile(r'\p{Latin}')
    import time
    tags=[kind+str(v) for kind in ('bpe','uni') for v in SIZES]
    pending=set(tags)
    streams=set()
    with mp.get_context('fork').Pool(8) as pool:
        jobs={}
        while pending:
            for tag in list(pending):
                if tag in jobs:
                    if jobs[tag].ready():
                        streams.add(jobs[tag].get())
                        pending.remove(tag)
                elif (D/tag/'manifest.json').exists():
                    jobs[tag]=pool.apply_async(report,(tag,))
            if pending:time.sleep(3)
    require(len(streams)==1,'unequal training stream')
