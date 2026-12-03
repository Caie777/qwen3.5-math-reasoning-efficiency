"""Paired frozen evaluation, one original generator per arm, compact resumable receipts."""
import random
import re
import statistics
import time

from scripts import report_weight_edit_v2 as rep
from scripts import thinking_lora_sft_v1_model as m

io=m.io
KEYS=('strict_correct','autonomous_close','wrong_eos','cap','final_correct','failed')
CROSS_KEYS=('correct','correct_eos','cap')


def dev_batch(e,rows,arm,cfg):
    raw, perf=e.generate(rows,'on',arm,cfg['eval']['cap'])
    compact=[]
    for r in raw:
        q=r['result'];s=r['metrics'];err=r['error']
        ids=err['raw_generated_ids'] if err else q['raw_generated_ids']
        values=dict(strict_correct=bool(not err and s['primary'] and q['normal_termination']),
            autonomous_close=bool(not err and q['valid_close'] and s['autonomous_close_position'] is not None),
            wrong_eos=bool(not err and s['natural_eos'] and s['explicit_prediction'] is not None and not s['explicit_correct']),
            cap=len(ids)==cfg['eval']['cap'],final_correct=bool(not err and s['explicit_correct']),failed=err is not None)
        compact.append(dict(sample_id=r['sample']['sample_id'],prompt_hash=r['prompt_ids_sha256'],ids=ids,tokens=len(ids),
                            observed_close=bool(q and q['observed_close_boundary']),prediction=s['explicit_prediction'] if s else None,
                            stop='error:'+err['kind'] if err else q['stop_reason'],**values))
    return compact,perf


def cross_sample(e,row,cfg):
    text=e.tok.apply_chat_template([dict(role='user',content=row['question']+'\nReply with exactly one letter A, B, C, or D.')],
        tokenize=False,add_generation_prompt=True,enable_thinking=False)
    if not text.endswith('<think>\n\n</think>\n\n'):raise ValueError('Non-Thinking template drift')
    ids=e.tok(text,add_special_tokens=False)['input_ids'];t=e.torch;x=t.tensor([ids]);start=time.perf_counter()
    with t.inference_mode():
        out=e.model.generate(input_ids=x,attention_mask=t.ones_like(x),max_new_tokens=cfg['eval']['cross_cap'],
            do_sample=False,num_beams=1,use_cache=True,eos_token_id=e.tok.eos_token_id,pad_token_id=e.pad)[0,len(ids):].tolist()
    seconds=time.perf_counter()-start;stop=bool(out and out[-1]==e.tok.eos_token_id)
    text=e.tok.decode(out[:-1] if stop else out,skip_special_tokens=False).strip(); hit=re.fullmatch('[ABCD]',text)
    correct=bool(hit and hit.group()==row['answer'])
    return [dict(sample_id=row['sample_id'],prompt_hash=io.digest(ids),ids=out,tokens=len(out),prediction=text,
                 correct=correct,correct_eos=correct and stop,cap=len(out)==cfg['eval']['cross_cap'])],dict(generation_seconds=seconds,effective_tokens=len(out))


def batch_iter(out,bundle,cfg,arm):
    run=io.digest(cfg)
    for split,size in [('dev',cfg['eval']['batch']),('cross',1)]:
        for j in range(0,len(bundle[split]),size):
            xs=bundle[split][j:j+size]; path=out/'generation'/split/f'{j:03}-{arm}.json'
            identity=dict(run_id=run,split=split,start=j,arm=arm,samples_sha256=io.digest(xs))
            yield split,path,xs,identity


def read_batch(path,identity):
    q=io.read_json(path)
    if q['identity']!=identity or q['digest']!=io.digest(q['result']):raise ValueError(f'Batch identity or digest: {path}')
    return q['result']


def run_arm(out,bundle,cfg,arm):
    wanted=[]
    for split,path,xs,identity in batch_iter(out,bundle,cfg,arm):
        if path.exists():read_batch(path,identity)
        else:wanted.append((split,path,xs,identity))
    if not wanted:return
    e=m.v3.Engine('clc',cfg['eval']['threads']); t=e.torch
    if arm=='sft':
        f=out/'training/adapter.pt'; done=io.read_json(out/'training/complete.json')
        if done['run_id']!=io.digest(cfg) or m.hash_file(f)!=done['adapter_sha256']:raise ValueError('Unsealed SFT adapter')
        m.restore(t,m.install(e),t.load(f,map_location='cpu',weights_only=True))
    elif arm!='clc':raise ValueError('Unknown arm')
    e.model.eval()
    for split,path,xs,identity in wanted:
        rows,perf=(dev_batch(e,xs,arm,cfg) if split=='dev' else cross_sample(e,xs[0],cfg))
        result=dict(rows=rows,performance=perf)
        io.publish(path,dict(identity=identity,result=result,digest=io.digest(result)))
        print('GENERATED',arm,split,identity['start'],round(perf['generation_seconds'],2),flush=True)


def quantiles(xs):
    ys=sorted(xs)
    def q(frac):
        j=(len(ys)-1)*frac;a=int(j);b=min(a+1,len(ys)-1);return ys[a]+(j-a)*(ys[b]-ys[a])
    return dict(mean=statistics.mean(ys),p10=q(.10),median=q(.50),p90=q(.90),p95=q(.95),min=ys[0],max=ys[-1])


def report(out,bundle,cfg):
    data={split:{arm:[] for arm in ('clc','sft')} for split in ('dev','cross')}
    perfs={split:{arm:[] for arm in ('clc','sft')} for split in data}
    for arm in ('clc','sft'):
        for split,path,xs,identity in batch_iter(out,bundle,cfg,arm):
            q=read_batch(path,identity)
            if [r['sample_id'] for r in q['rows']]!=[r['sample_id'] for r in xs]:raise ValueError('Batch wrong rows')
            data[split][arm].extend(q['rows']);perfs[split][arm].append(q['performance'])
    result={}; lines=['# Thinking LoRA-SFT V1：配对生成评测','', '指标分母含执行失败；生成长度包括已产生的 token。置信区间为按题配对百分位 bootstrap。','']
    rng=random.Random(cfg['seed'])
    for split,arms in data.items():
        n=len(bundle[split]); keys=KEYS if split=='dev' else CROSS_KEYS; pairs=[]; comp=[]
        for a,b in zip(arms['clc'],arms['sft']):
            if (a['sample_id'],a['prompt_hash'])!=(b['sample_id'],b['prompt_hash']):raise ValueError('Pair prompt drift')
            k='strict_correct' if split=='dev' else 'correct_eos'
            minimal=lambda r: {field:value for field,value in r.items() if field!='ids'}
            pairs.append(dict(sample_id=a['sample_id'],clc=minimal(a),sft=minimal(b),
                change=('improved' if b[k] and not a[k] else 'regressed' if a[k] and not b[k] else 'unchanged'),token_delta=b['tokens']-a['tokens']))
            comp.append(dict(base=a,clc=b))
        values=[r['token_delta'] for r in pairs]; bs=[statistics.mean(rng.choices(values,k=n)) for _ in range(4000)]
        ci=statistics.quantiles(bs,n=100,method='inclusive'); stats={}
        for arm,rows in arms.items():
            p=perfs[split][arm]; wall=sum(x['generation_seconds'] for x in p)
            stats[arm]=dict(counts={k:sum(r[k] for r in rows) for k in keys},rates={k:sum(r[k] for r in rows)/n for k in keys},
                generated_length=quantiles([r['tokens'] for r in rows]),effective_tokens_per_second=sum(x['effective_tokens'] for x in p)/wall,
                generation_seconds=wall,peak_rss_bytes=max((x.get('sampled_peak_rss_bytes',0) for x in p),default=0))
        comparisons=rep.paired(comp,keys,draws=4000)
        result[split]=dict(n=n,arms=stats,paired=comparisons,items=pairs,
             length_delta_mean=statistics.mean(values),length_delta_ci95=[(ci[1]+ci[2])/2,(ci[96]+ci[97])/2])
        lines.extend([f'## {split}（{n} 道）','', '| 指标 | CLC-sel | SFT | 差值百分点（95% 配对区间） |','|---|---:|---:|---:|'])
        for k in keys:
            q=comparisons[k];c=q['ci95_percentage_points']
            lines.append(f"| {k} | {stats['clc']['rates'][k]:.2%} | {stats['sft']['rates'][k]:.2%} | {q['clc_minus_base_percentage_points']:+.2f} [{c[0]:+.2f}, {c[1]:+.2f}] |")
        for arm,q in stats.items():lines.append(f"- {arm}: 长度 {q['generated_length']}；{q['effective_tokens_per_second']:.2f} tok/s，{q['generation_seconds']:.1f}s。")
        lines.extend(['','逐题改善、退化和长度差在 evaluation.json；cross 为小型固定兼容性哨兵，不用于模型选择。',''])
    path=out/'EVALUATION.md';text='\n'.join(lines)+'\n'
    if path.exists() and path.read_text()!=text:raise ValueError('Existing evaluation report differs')
    path.write_text(text,encoding='utf-8');io.immutable_json(out/'evaluation.json',dict(run_id=io.digest(cfg),**result))
