"""Private, offline byte BPE. No auto-fit, user paths to raw data or pickle."""
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from hashlib import sha256
from importlib.metadata import version
from itertools import accumulate
import json
import os
from pathlib import Path
import re
import unicodedata

import refs
from contract import digest

SPECIAL = ['bos','eos','pad','system','user','assistant','eot']
WORD = r"\p{L}[\p{L}\p{M}]*(?:['’ʼ]\p{L}[\p{L}\p{M}]*)*"
PATTERN = r" ?" + WORD + r"|\p{N}{1,2}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"
POLICY = 'be-byte-v1/components-1pct/sha-source-100M-15k'
VECTORS = ('ў Ў у\u0306 і ё ґ а\u0301','п’еса з\'ява абʼём','Łódź 1918–2027\r\n😀',
           '\u00a0  \t', *('<|'+s+'|>' for s in SPECIAL))


def check(ok, error):
    if not ok:
        raise ValueError(error)


def valid_sha(v):
    return type(v) is str and bool(re.fullmatch('[a-f0-9]{64}',v))


def config(p):
    cfg = p['tokenizer']
    refs.masks(p['recipe'])
    check(p['snapshot']=='v21' and valid_sha(p['data_lock']) and type(p['seed']) is int
          and cfg['candidate']=='byte_bpe' and cfg['template']=='be-chat-1'
          and type(cfg['vocab']) is int and cfg['vocab'] in (8192,16384,24576,32768)
          and cfg['specials']==SPECIAL, 'unsupported tokenizer profile or missing lock')
    return cfg


def versions():
    return dict(unicode=unicodedata.unidata_version,
                **{name:version(name) for name in ('regex','rustbpe','tiktoken')})


def partition(seed, component):
    check(valid_sha(component),'component')
    return 'dev' if int(digest([POLICY,seed,component]),16)%100 == 0 else 'fit'


def selected(p, path, pin, subset):
    check(valid_sha(pin) and subset in ('fit','dev'),'missing decisions pin or unknown subset')
    for row in refs.train(path,pin,p['recipe']):
        if partition(p['seed'],row['component'])==subset:
            yield row


def prefix(text, limit):
    import regex
    if len(text)<=limit:
        return text
    end = 0
    for m in regex.finditer(r'\X',text):
        if m.end()>limit:
            break
        end = m.end()
    return text[:end]


def sample(p, path, pin):
    # Two bounded scans. Keep only metadata outside the short-lived fit sample.
    candidates = []
    for r in selected(p,path,pin,'fit'):
        key = digest([p['seed'],r['source'],r['sha']])
        candidates.append((bytes.fromhex(key),bytes.fromhex(r['sha']),min(15000,len(r['text']))))
    candidates.sort()
    plan, remaining = {}, 100_000_000
    for _, sha, length in candidates:
        if not remaining:
            break
        plan[sha.hex()] = min(remaining,length)
        remaining -= plan[sha.hex()]
    del candidates
    texts, counts = {}, Counter()
    for r in selected(p,path,pin,'fit'):
        sha = r['sha']
        if sha in plan:
            text = prefix(r['text'],plan[sha])
            check(text and sha not in texts,'empty grapheme prefix or duplicate')
            texts[sha] = text
            counts[r['source']] += len(text)
    check(plan and plan.keys()==texts.keys(),'missing fit records')
    stream = sha256()
    for sha in plan:
        b = texts[sha].encode()
        stream.update(bytes.fromhex(sha)+len(b).to_bytes(8,'big')+b)
    return [texts[k] for k in plan], stream.hexdigest(), dict(counts)


def stable(obj):
    return json.dumps(obj,sort_keys=True,allow_nan=False,separators=(',',':')).encode()


class ByteBPE:
    def __init__(self, manifest, raw):
        check(sha256(raw).hexdigest()==manifest['artifact'],'ranks SHA')
        ranks = json.loads(raw)
        size = manifest['vocab']-len(SPECIAL)
        check(type(ranks) is list and len(ranks)==size and stable(ranks)==raw,'rank count/encoding')
        pieces = [bytes.fromhex(s) for s in ranks]
        check(len(set(pieces))==size and all(pieces) and
              all(s==b.hex() for s,b in zip(ranks,pieces,strict=True)) and
              set(pieces[:256])=={bytes([i]) for i in range(256)},'byte alphabet')
        ids = {s:size+i for i,s in enumerate(SPECIAL)}
        check(digest(ids)==digest(manifest['ids']),'id map')
        import tiktoken
        specials = {'<|'+s+'|>':i for s,i in ids.items()}
        self._enc = tiktoken.Encoding(name='belka-be-byte-v1',pat_str=PATTERN,
            mergeable_ranks={b:i for i,b in enumerate(pieces)},special_tokens=specials,
            explicit_n_vocab=manifest['vocab'])
        check(self._enc.n_vocab==manifest['vocab'] and
              all(self._enc.decode_single_token_bytes(i)==b for i,b in enumerate(pieces)) and
              all(self._enc.encode_single_token(s)==i and self._enc.decode_single_token_bytes(i)==s.encode()
                  for s,i in specials.items()),'decoder map')
        self.manifest = manifest
        self.lengths = [len(b) for b in pieces]+[0]*len(SPECIAL)
        self._limit = size
        self.probe = digest([(s,self.encode(s)) for s in VECTORS])

    def encode(self, text):
        raw = text.encode('utf-8','strict')
        ids = self._enc.encode_ordinary(text)
        check(self.decode_bytes(ids)==raw,'non-reversible encoding')
        return ids

    def decode_bytes(self, ids):
        ids = list(ids)
        check(all(type(i) is int and 0<=i<self._limit for i in ids),'control or OOV')
        return self._enc.decode_bytes(ids)


def metadata(p):
    cfg = config(p)
    return dict(schema=POLICY,algorithm=cfg['candidate'],vocab=cfg['vocab'],template=cfg['template'],
                data=p['data_lock'],fit_split='train',recipe=p['recipe'],seed=p['seed'],
                pattern=PATTERN,versions=versions(),code=sha256(Path(__file__).read_bytes()).hexdigest())


def load(root, profile):
    cfg = config(profile)
    root = Path(root)
    check(valid_sha(cfg['manifest_sha256']),'unpinned manifest')
    for path in (root,root/'manifest.json',root/'ranks.json'):
        check(not path.is_symlink(),'symlink')
    raw = (root/'manifest.json').read_bytes()
    check(sha256(raw).hexdigest()==cfg['manifest_sha256'],'manifest SHA')
    m = json.loads(raw)
    check(stable(m)==raw and all(m[k]==v for k,v in metadata(profile).items())
          and valid_sha(m['decisions']) and valid_sha(m['stream']),'incompatible metadata')
    tok = ByteBPE(m,(root/'ranks.json').read_bytes())
    check(tok.probe==m['probe'] and digest(tok.lengths)==m['bytes'],'decoder drift')
    return tok


def sync_directory(path):
    fd = os.open(path,os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def fit(root, profile, decisions_path, trusted_decisions_sha):
    """Only for a coordinator that already authenticated data lock and fit approval."""
    cfg = config(profile)
    root = Path(root)
    check(cfg['manifest_sha256'] is None and not root.exists() and not root.is_symlink(),
          'fit requires a new generation')
    return _fit_sample(root,profile,trusted_decisions_sha,
                       sample(profile,decisions_path,trusted_decisions_sha))


def _fit_sample(root,profile,trusted_decisions_sha,verified_sample):
    """Used only after a coordinator verified a shared sample from refs.train."""
    import rustbpe
    cfg=config(profile)
    root=Path(root)
    check(valid_sha(trusted_decisions_sha) and cfg['manifest_sha256'] is None
          and not root.exists() and not root.is_symlink(),'invalid fit binding')
    m=metadata(profile)
    texts,stream,counts=verified_sample
    check(valid_sha(stream) and sum(map(len,texts))==sum(counts.values())>0,'sample coverage')
    size = cfg['vocab']-len(SPECIAL)
    trainer = rustbpe.Tokenizer()
    trainer.train_from_iterator(iter(texts),size,pattern=PATTERN)
    check(trainer.get_pattern()==PATTERN,'unexpected split pattern')
    items = sorted((rank,bytes(piece)) for piece,rank in trainer.get_mergeable_ranks())
    check([i for i,b in items]==list(range(size)),'non-dense ranks')
    raw = stable([b.hex() for i,b in items])
    m.update(ids={s:size+i for i,s in enumerate(SPECIAL)},artifact=sha256(raw).hexdigest(),
             decisions=trusted_decisions_sha,stream=stream,source_characters=counts,documents=len(texts))
    tok = ByteBPE(m,raw)
    m.update(bytes=digest(tok.lengths),probe=tok.probe)
    root.mkdir(mode=0o700)
    for name,payload in [('ranks.json',raw),('manifest.json',stable(m))]:
        tmp = root/(name+'.pending')
        with tmp.open('xb') as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        tmp.rename(root/name)
        sync_directory(root)
    sync_directory(root.parent)
    return m


def percentile(histogram, p):
    count = 0
    for value,n in sorted(histogram.items()):
        count += n
        if count*100 >= p*sum(histogram.values()):
            return value
    return None


def metrics(tok, profile, decisions_path, trusted_decisions_sha):
    """Report only train-internal tokenizer-dev, never model validation."""
    import regex
    cfg = config(profile)
    check(digest(tok.manifest)==cfg['manifest_sha256'] and
          all(tok.manifest[k]==v for k,v in metadata(profile).items()) and
          tok.manifest['decisions']==trusted_decisions_sha,'dev lock')
    counts, freq, hist = defaultdict(Counter), Counter(), Counter()
    stream = sha256()
    slices=defaultdict(Counter)
    numbers=regex.compile(r'\p{N}+')
    for r in selected(profile,decisions_path,trusted_decisions_sha,'dev'):
        stream.update(bytes.fromhex(r['sha']))
        text = r['text']
        ids = tok.encode(text)
        freq.update(ids)
        raw = text.encode()
        offsets = list(accumulate(tok.lengths[i] for i in ids))
        boundaries = list(accumulate((len(c.encode()) for c in text),initial=0))
        data = Counter(docs=1,bytes=len(raw),tokens=len(ids),characters=len(text),
                       over_context=int(len(ids)+1>profile['model']['context']),
                       single_bytes=sum(tok.lengths[i]==1 for i in ids),
                       inside_utf8=sum((raw[i] & 192)==128 for i in offsets[:-1]))
        for word in regex.finditer(WORD,text):
            first = bisect_right(offsets,boundaries[word.start()])
            last = bisect_left(offsets,boundaries[word.end()])
            n = last-first+1
            hist[n] += 1
            data['words'] += 1
            data['fragments'] += n
            form=word.group()
            low=form.casefold()
            for group,match in (
                ('short_u','ў' in low or 'у\u0306' in low),
                ('apostrophe',any(ch in form for ch in "'’ʼ")),
                ('stress','\u0301' in form),
                ('capitalized',form[0].isupper()),
                ('latin',regex.search(r'\p{Latin}',form)),
                ('soft_sign_cluster',regex.search(r'[сзцн]ь[вбпмлцдст]',low)),
                ('long_word',len(form)>=12),
                ('old_letters',any(ch in low for ch in 'ѣѳѵъ')),
            ):
                if match:
                    slices[group].update(forms=1,pieces=n,split=int(n>1))
        for number in numbers.finditer(text):
            start=bisect_right(offsets,boundaries[number.start()])
            end=bisect_left(offsets,boundaries[number.end()])
            slices['numbers'].update(forms=1,pieces=end-start+1,split=int(end>start))
        counts['all'].update(data)
        counts['source:'+r['source']].update(data)
    check(counts['all']['tokens']>0,'empty tokenizer dev')
    report = {}
    for key,c in counts.items():
        check(c['tokens']>0,'empty source')
        report[key] = dict(c,bytes_per_token=c['bytes']/c['tokens'],
                           tokens_per_char=c['tokens']/c['characters'],
                           fragments_per_word=c['fragments']/c['words'] if c['words'] else None,
                           single_byte_fraction=c['single_bytes']/c['tokens'],
                           internal_utf8_boundaries_per_token=c['inside_utf8']/c['tokens'])
    return dict(by_source=report,
                diagnostics={k:dict(c,pieces_per_form=c['pieces']/c['forms'])
                             for k,c in slices.items()},
                dev_sha256=stream.hexdigest(),manifest=cfg['manifest_sha256'],
                word_percentiles={str(k):percentile(hist,k) for k in (50,95,99)},
                dev_ranks_below={str(k):sum(freq[i]<k for i in range(tok._limit)) for k in (1,10,100)})
