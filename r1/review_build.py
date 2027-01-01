"""Static inspection only. Never imports BELKA, third party libraries or data."""
import ast, json, pathlib, hashlib, sys
root=pathlib.Path(__file__).resolve().parent
trees={p.stem:ast.parse(p.read_bytes(),str(p)) for p in root.glob('*.py')}
modules=next(ast.literal_eval(n.value.func.value).split() for n in trees['plan'].body
             if isinstance(n,ast.Assign) and n.targets[0].id=='SRC')
if not set(modules)<=set(trees):
    raise ValueError('missing module')
for name in modules:
    for x in ast.walk(trees[name]):
        if isinstance(x,ast.ImportFrom):
            imports=[x.module]
            if x.module in trees:
                exports={n.name for n in trees[x.module].body if isinstance(n,(ast.ClassDef,ast.FunctionDef))}
                exports.update(n.id for n in ast.walk(trees[x.module])
                               if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Store))
                if any(alias.name not in exports for alias in x.names):
                    raise ValueError((name,x.module,x.lineno))
        elif isinstance(x,ast.Import):
            imports=[v.name for v in x.names]
        else:
            continue
        for mod in imports:
            base=mod.split('.')[0]
            if base not in sys.stdlib_module_names and base not in modules and base not in {
                'torch','numpy','pyarrow','regex','rustbpe','tiktoken'}:
                raise ValueError('unexpected dependency '+base)
p=json.loads((root/'profile.json').read_text())
m=p['model']
d=m['width']
count=m['layers']*(4*d*d+3*d*m['ffn']+2*d)+d+d*p['tokenizer']['vocab']
if count!=71450240 or p['launch'] or p['data_lock'] or m['heads']*m['head_dim']!=d:
    raise ValueError('default profile mismatch')
print(len(trees),'AST;',len(modules),'runtime modules;',count,'parameters; disabled')

target=json.loads((root/'target.json').read_text())
p['model'].update(layers=16,width=768,heads=12,kv_heads=12,ffn=2048)
p['tokenizer']['vocab']=32768
if target!=p or target['launch'] is not False or target['data_lock'] is not None or target['tokenizer']['manifest_sha256'] is not None:
    raise ValueError('target mismatch or bound assets')
m=target['model']
d=m['width']
count=m['layers']*(4*d*d+3*d*m['ffn']+2*d)+d+d*target['tokenizer']['vocab']
if count!=138437376 or target['base']['passes']!=2:
    raise ValueError('target budget mismatch')
print('Target',count,'parameters; disabled')
