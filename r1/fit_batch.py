"""One fixed train-only stream in RAM, one tokenizer per child. One run only."""
import sys,os,copy,time,traceback
from pathlib import Path
import multiprocessing as mp
from tok_inputs import D,load,sample,be,SIZES
from plan import require,sha
from contract import digest
import json


def spm():
    sys.path.append('/home/ubuntu/qwen06-full-20261110/.venv/lib/python3.12/site-packages')
    import sentencepiece
    return sentencepiece

def fit(job):
    kind,size=job
    tag=kind+str(size)
    root=D/tag
    p=copy.deepcopy(profile)
    p['tokenizer']['vocab']=size
    start=time.monotonic()
    try:
        if kind=='bpe':
            os.environ['RAYON_NUM_THREADS']='3'
            m=be._fit_sample(root,p,data['decisions'],(texts,stream,counts))
            p['tokenizer']['manifest_sha256']=digest(m)
            be.load(root,p)
        else:
            sp=spm()
            root.mkdir(mode=0o700)
            with (root/'unigram.model').open('xb') as f:
                sp.SentencePieceTrainer.train(sentence_iterator=iter(texts),model_writer=f,
                    model_type='unigram',vocab_size=size-7,character_coverage=0.99995,
                    normalization_rule_name='identity',remove_extra_whitespaces=False,
                    add_dummy_prefix=False,byte_fallback=True,split_digits=True,
                    shuffle_input_sentence=False,num_threads=3,max_sentence_length=100000,
                    bos_id=-1,eos_id=-1,pad_id=-1,unk_id=0,minloglevel=2)
            model=sp.SentencePieceProcessor(model_file=str(root/'unigram.model'))
            require(model.vocab_size()==size-7,'wrong size')
            m=dict(algorithm='unigram',data=p['data_lock'],fit_split='train',stream=stream,
                   vocab=size,source_characters=counts,documents=len(texts),version=sp.__version__,
                   artifact=sha(root/'unigram.model'),decisions=data['decisions'],
                   ids={k:size-7+i for i,k in enumerate(be.SPECIAL)})
            (root/'manifest.json').write_bytes(be.stable(m))
        print('fit OK',tag,round(time.monotonic()-start,1),digest(m),flush=True)
        return tag
    except Exception as e:
        print('ERROR',tag,type(e).__name__,str(e)[:115] if kind=='bpe' else '',flush=True)
        traceback.print_tb(e.__traceback__)
        return None

if __name__=='__main__':
    data,audit,profile=load()
    print('admission verified',data['decisions'],flush=True)
    texts,stream,counts,dev=sample(data,audit,profile)
    print('shared stream',stream,flush=True)
    del dev
    jobs=[(kind,size) for kind in ('bpe','uni') for size in (16384,32768,8192,24576) if not (D/(kind+str(size))/'manifest.json').exists()]
    with mp.get_context('fork').Pool(5,maxtasksperchild=1) as pool:
        for x in pool.imap_unordered(fit,jobs):pass
