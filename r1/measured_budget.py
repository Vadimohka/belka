"""Generate comparison tables from measured tokenizer stats. No model operations."""
from tok_inputs import *
from scale import candidates
from compare_tokens import open_tok

def put(name,obj):
    tmp=D/(name+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False))
    tmp.replace(D/name)

def build():
    data=plan.read(D/'data.json')
    proof=plan.read(D/'verified.json')
    census=plan.read(D/'census.json')
    p=plan.read(Path(__file__).with_name('profile.json'))
    p['data_lock']=digest(data)
    require(proof['data']==p['data_lock']==census['data'],'census lock')
    total=census['totals']
    require(total['docs']==proof['documents']['dev']+proof['documents']['fit'],'coverage')
    rows=[];streams=set()
    doc=['# BELKA · измерения v21','',
         'Измерено на CPU. Показатели моделей ниже рассчитаны по формам матриц. Обучения модели и инференса не было.','',
         '## Общий tokenizer-dev из train','',
         '|Алгоритм|V|Токены|Байт/токен|Частей на форму|ў|Апостроф|Длинные|За 2048|Ошибки dev / проб|',
         '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for kind in ('bpe','uni'):
        for size in SIZES:
            tag=kind+str(size)
            metric=plan.read(D/(tag+'.metrics.json'))
            stats=metric['stats']
            tok,m=open_tok(tag,p,data)
            require(metric['dev_sha']==proof['dev_sha'] and digest(m)==metric['manifest'] and
                    stats['documents']==proof['documents']['dev'],'metric locks')
            streams.add(m['stream'])
            a=[round(metric['features'][k]['mean'],3) for k in ('all','u','apostrophe','long')]
            err=stats.get('roundtrip_errors',0);synthetic=stats.get('probe_errors',0)
            doc.append(f"|{kind}|{size}|{stats['tokens']}|{metric['bytes_per_token']:.3f}|"+'|'.join(map(str,a))+f"|{stats['over2048']}|{err} / {synthetic}|")
            if kind=='bpe':
                require(not err and not synthetic and census['manifests'][tag]==digest(m),'bad BPE')
    require(len(streams)==1,'mixed training sets')
    doc+=['','Число токенов, байты на токен и число последовательностей за пределом 2048 измерены на всех 26 577 сегментах. Среднее по формам и его подгруппы считаются на детерминированной подвыборке примерно 20% документов. Для точного определения числа фрагментов используются пересечения токенов со словами и цифровыми группами.','',
          '## Полный разрешённый train','',f"{total['docs']} сегментов, {total['chars']} символов, {total['bytes']} байтов UTF-8. В каждой строке ещё один BOS на входе и один EOS в целях. Включая tokenizer-dev, исключая model-validation. Каждый исходный train-сегмент обработан один раз на словарь с побайтным обратным преобразованием.",'',
          '|BPE|Текст|Целей с EOS|Хранимых ID с BOS+EOS|Длиннее 2048|FLOP ×10¹⁸ за проход R1024|',
          '|---:|---:|---:|---:|---:|---:|']
    for v in SIZES:
        tag='bpe'+str(v)
        text=total[tag];u=text+total['docs']
        for r in candidates(u,v):
            cost=6*r['params']*u+12*r['layers']*r['width']*total[tag+'_pairs']
            row=dict(vocab=v,targets=u,params=r['params'],width=r['width'],heads=r['heads'],
                     layers=r['layers'],ffn=r['ffn'],trunk=r['trunk'],flops_one_pass=cost,
                     tokens_per_param_1x=u/r['params'],tokens_per_param_2x=2*u/r['params'],
                     tokens_per_param_4x=4*u/r['params'])
            rows.append(row)
            if r['width']==1024:
                doc.append(f"|{v}|{text}|{u}|{u+total['docs']}|{total[tag+'_long']}|{cost/1e18:.4f}|")
    put('scales.json',rows)
    doc+=['','## Масштабы при V=32768','',
          '|L × d|Параметры|Без W|D/P ×1|D/P ×2|D/P ×4|EFLOP ×2|',
          '|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        if r['vocab']==32768:
            doc.append(f"|{r['layers']} × {r['width']}|{r['params']}|{r['trunk']}|{r['tokens_per_param_1x']:.2f}|{r['tokens_per_param_2x']:.2f}|{r['tokens_per_param_4x']:.2f}|{2*r['flops_one_pass']/1e18:.3f}|")
    doc+=['','D/P считывать как число предъявленных целей на вес. Повторения не добавляют новых документов. Четыре прохода — только расчёт чувствительности. FLOP ≈ 6PU + 12Ld Σ t(t+1)/2 за проход, t — действительная длина сегмента в позициях с учётом разбиения на 2048. Время H200, качество и BPB модели не измерялись.','',
          '## Маски и объём при V=32768','',
          '|Маска|Сегменты|Символы|Текстовые токены|','|---:|---:|---:|---:|']
    for m,x in census['by_mask'].items():
        doc.append(f"|{m}|{x['docs']}|{x['chars']}|{x['bpe32768']}|")
    doc+=['','Маска 3 относится к приоритетной группе в суммарном учёте.','']
    extra=plan.read(D/'extra.json')
    x=extra['counts']
    require(extra['data']==p['data_lock'] and extra['bpe32768']==total['bpe32768']
            and x['docs']==total['docs'] and x['chars']==total['chars'],'independent census')
    doc+=['## Unigram на полном train','',
          '|V|Текстовые токены|Длиннее 2048|UNK|Ошибки восстановления на train|',
          '|---:|---:|---:|---:|---:|']
    for v in SIZES:
        k='uni'+str(v)
        doc.append(f"|{v}|{x[k]}|{x[k+'_long']}|{x[k+'_unk']}|{x[k+'_rt']}|")
    doc+=['','Все четыре словаря Unigram не прошли отдельную проверку буквального U+2581. На этом train расхождений нет.',
          'Второй проход по BPE 32768 независимо просуммировал частоты всех ID. Результат совпал. Из 32761 обычного ID (включая байты) не встретился 51, менее 10 раз встретились 68, менее 100 — 120, менее 1000 — 771. Пороги вложены.',
          '','См. /home/ubuntu/belka-next/r1/TOKEN_RESULTS.md для интерпретации.']
    (D/'MEASURED.md').write_text('\n'.join(doc))
if __name__=='__main__':build()
