"""Unchanged SFT dev/cross protocol; archived CLC and SFT paired controls."""
import random
import statistics

from scripts import thinking_lora_sft_v1_eval as e
from scripts import thinking_grpo_v1_core as c

io,m=c.io,c.m
ARMS=('clc','sft','grpo')
CATEGORIES={(True,True):'both_correct',(True,False):'sft_regressed',(False,True):'sft_gained',(False,False):'both_incorrect'}
EXPECTED=dict(both_correct=21,sft_regressed=20,sft_gained=26,both_incorrect=61)


def controls(sft,old,oldcfg):
    rows={a:{'dev':[],'cross':[]} for a in ('clc','sft')}; perf={a:{'dev':[],'cross':[]} for a in rows}; bind={}
    for arm in rows:
        for split,path,xs,ident in e.batch_iter(sft,old,oldcfg,arm):
            q=e.read_batch(path,ident)
            if [r['sample_id'] for r in q['rows']]!=[r['sample_id'] for r in xs]:raise ValueError('Archived baseline batch has wrong samples')
            rows[arm][split].extend(q['rows']);perf[arm][split].append(q['performance'])
            bind[str(path.relative_to(sft))]=io.digest(q)
    counts=dict.fromkeys(EXPECTED,0)
    for x,y in zip(rows['clc']['dev'],rows['sft']['dev']):
        if (x['sample_id'],x['prompt_hash'])!=(y['sample_id'],y['prompt_hash']):raise ValueError('Archived prompt identity differs')
        counts[CATEGORIES[(x['strict_correct'],y['strict_correct'])]]+=1
    if counts!=EXPECTED:raise ValueError(f'Unexpected baseline strata: {counts}')
    if tuple(map(len,(old['dev'],old['cross'])))!=(128,8):raise ValueError('Incorrect frozen evaluation inventory')
    return rows,perf,io.digest(bind)


def run(out,old,cfg):
    pending=[]
    for split,path,xs,ident in e.batch_iter(out,old,cfg,'grpo'):
        if path.exists():e.read_batch(path,ident)
        else:pending.append((split,path,xs,ident))
    if not pending:return
    f=out/'final_adapter.pt';done=io.read_json(out/'training_complete.json')
    if done['run_id']!=io.digest(cfg) or done['cursor']!=512 or done['final_adapter_sha256']!=m.hash_file(f):raise ValueError('Final adapter is unsealed')
    engine=m.v3.Engine('clc',cfg['eval']['threads']);t=engine.torch
    adam=t.load(f,map_location='cpu',weights_only=True)
    if c.tensor_hash(adam.items(),t)!=done['final_adapter_tensor_hash']:raise ValueError('Final adapter tensor identity mismatch')
    m.restore(t,m.install(engine),adam);engine.model.eval()
    for split,path,xs,ident in pending:
        rows,perf=e.dev_batch(engine,xs,'grpo',cfg) if split=='dev' else e.cross_sample(engine,xs[0],cfg)
        q=dict(rows=rows,performance=perf);io.publish(path,dict(identity=ident,digest=io.digest(q),result=q))
        print('GENERATED grpo',split,ident['start'],round(perf['generation_seconds'],2),flush=True)


def ci_mean(values,seed):
    rng=random.Random(seed);n=len(values)
    draws=sorted(statistics.mean(rng.choices(values,k=n)) for _ in range(4000))
    def q(p):
        v=(len(draws)-1)*p;i=int(v);return draws[i]+(v-i)*(draws[min(i+1,len(draws)-1)]-draws[i])
    return [q(.025),q(.975)]


def report(out,sft,old,oldcfg,cfg):
    rows,perf,bind=controls(sft,old,oldcfg)
    if bind!=cfg['baseline_batches_sha256']:raise ValueError('Baseline batches changed')
    rows['grpo']=dict(dev=[],cross=[]);perf['grpo']=dict(dev=[],cross=[])
    for split,path,xs,ident in e.batch_iter(out,old,cfg,'grpo'):
        q=e.read_batch(path,ident)
        if [r['sample_id'] for r in q['rows']]!=[x['sample_id'] for x in xs]:raise ValueError('GRPO result row identity')
        rows['grpo'][split].extend(q['rows']);perf['grpo'][split].append(q['performance'])
    result=dict(run_id=io.digest(cfg),strata={},splits={}); text=['# Thinking GRPO V1 正式配对评测','',
        '仅使用此前冻结的 128 道 Thinking dev 和 8 道 Non-Thinking cross；CLC 与 SFT 为原保存结果，无重跑。训练奖励不能作为泛化表现。','']
    for split in ('dev','cross'):
        n=len(old[split]); keys=e.KEYS if split=='dev' else e.CROSS_KEYS; stats={};paired={};items=[]
        text+=['',f'## {split}（{n} 题）','', '| 指标 | CLC-sel | Thinking SFT | GRPO | GRPO–SFT 95% 配对区间 (pp) |','|---|---:|---:|---:|---:|']
        for arm in ARMS:
            r=rows[arm][split];p=perf[arm][split]
            wall=sum(x['generation_seconds'] for x in p)
            stats[arm]=dict(counts={k:sum(x[k] for x in r) for k in keys},rates={k:sum(x[k] for x in r)/n for k in keys},
                generated_length=e.quantiles([x['tokens'] for x in r]),generation_seconds=wall,
                effective_tokens_per_second=sum(x['effective_tokens'] for x in p)/wall)
        for a,b,g in zip(*(rows[arm][split] for arm in ARMS)):
            if len({(x['sample_id'],x['prompt_hash']) for x in (a,b,g)})!=1:raise ValueError('Three-arm prompt drift')
            items.append(dict(sample_id=a['sample_id'],**{arm:{k:v for k,v in x.items() if k not in ('ids','sample_id')}
                               for arm,x in zip(ARMS,(a,b,g))}))
        for baseline in ('clc','sft'):
            a=rows[baseline][split];b=rows['grpo'][split]
            z=[y['tokens']-x['tokens'] for x,y in zip(a,b)]
            paired[f'grpo_minus_{baseline}']=dict(metrics=e.rep.paired([dict(base=x,clc=y) for x,y in zip(a,b)],keys,draws=4000),
                mean_tokens_delta=statistics.mean(z),ci95_tokens_delta=ci_mean(z,cfg['seed']))
        for k in keys:
            comp=paired['grpo_minus_sft']['metrics'][k];a,b=comp['ci95_percentage_points']
            text.append(f"| {k} | {stats['clc']['rates'][k]:.2%} | {stats['sft']['rates'][k]:.2%} | {stats['grpo']['rates'][k]:.2%} | [{a:+.2f}, {b:+.2f}] |")
        for arm,q in stats.items():text.append(f"- {arm}: 长度 {q['generated_length']}；{q['effective_tokens_per_second']:.2f} tok/s；{q['generation_seconds']:.1f}s。")
        result['splits'][split]=dict(n=n,arms=stats,paired=paired,items=items)
        if split=='dev':
            strata={k:[] for k in EXPECTED}
            for a,b,g in zip(*(rows[arm][split] for arm in ARMS)):
                strata[CATEGORIES[a['strict_correct'],b['strict_correct']]].append((g['sample_id'],g['strict_correct']))
            text+=['','### 基线题目分层：GRPO 严格正确完成','']
            for k,g in strata.items():
                values=[int(y) for _,y in g];rate=statistics.mean(values);ci=ci_mean(values,cfg['seed']);ids=[i for i,b in g if b]
                result['strata'][k]=dict(n=len(g),grpo_strict_correct=sum(values),rate=rate,ci95=ci,grpo_correct_sample_ids=ids)
                text.append(f'- {k}：{sum(values)}/{len(g)}（{rate:.2%}，95% [{ci[0]:.2%}, {ci[1]:.2%}]）。')
    io.immutable_json(out/'evaluation.json',result)
    (out/'EVALUATION.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
