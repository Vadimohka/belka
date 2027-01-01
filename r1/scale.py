"""Budget deployment candidates. Arithmetic only, never selects weights by P alone."""
from math import ceil

SHAPES=((12,512,1408),(12,640,1792),(16,768,2048),(16,1024,2688),
        (24,1280,3456),(24,1536,4096),(20,2048,5504))


def candidates(unique,vocab,passes=2):
    if type(unique) is not int or unique<1 or vocab not in (8192,16384,24576,32768):
        raise ValueError('require a measured training census')
    for l,d,f in SHAPES:
        trunk=l*(4*d*d+3*d*f+2*d)+d
        p=trunk+vocab*d
        yield dict(layers=l,width=d,heads=d//64,kv_heads=d//64,ffn=f,params=p,
                   trunk=trunk,targets_per_parameter=passes*unique/p,
                   min_unique=ceil(16*p/passes),comparison=passes*unique>=16*p,
                   flops_upper_dense=passes*unique*(6*p+6*l*d*2049))


def check_shape(profile, targets):
    m=profile['model']
    for row in candidates(targets,profile['tokenizer']['vocab'],profile['base']['passes']):
        if all(m[k]==row[k] for k in ('layers','width','heads','kv_heads','ffn')):
            return row
    raise ValueError('unreviewed model shape')
