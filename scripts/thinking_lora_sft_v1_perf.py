"""Bounded one-factor-at-a-time comparisons; never use evaluation labels to select."""
import math
import statistics

from scripts.thinking_lora_sft_v1_model import BASELINE, io

GIB=2**30


def representatives(rows):
    lens=lambda i:len(rows[i]['prompt'])+len(rows[i]['reply'])
    ids=sorted(range(len(rows)),key=lambda i:(lens(i),i)); n=len(ids)
    return {'short':ids[0],'medium':ids[n//2],'long':ids[-1]}


def compare(x,y):
    if abs(x['loss']-y['loss'])>5e-5:raise ValueError('Assistant CE changed across resource profiles')
    for k,atol in (('grad',3e-6),('grad_norms',5e-6)):
        if len(x[k])!=len(y[k]) or not all(math.isclose(a,b,rel_tol=.004,abs_tol=atol) for a,b in zip(x[k],y[k])):
            raise ValueError(f'LoRA gradient fingerprint changed across resource profile: {k}')


def run(out,bundle,invoke):
    target=out/'recommendation.json'
    if target.exists():return io.read_json(target)
    train=bundle['train']; idx=representatives(train); medium=idx['medium']
    completed=[]
    def trial(tag,profile,specs):
        rc=invoke(tag,profile,specs);completed.append(dict(tag=tag,profile=dict(profile),results=rc));return rc
    main=(('official_medium','train',medium),('archive_1208','archive',0))
    current=BASELINE.copy(); ref=trial('baseline',current,main); previous=ref
    for key, candidates in [('delta',(256,512)),('tile',(32,64)),('ckpt',('selective',)),('packed',(False,)),('threads',(8,))]:
        base_profile=current.copy(); best=previous
        for value in candidates:
            profile={**base_profile,key:value}; tag=f'{key}-{str(value).lower()}'
            rows=trial(tag,profile,main)
            for label,_,_ in main: compare(ref[label],rows[label])
            def rank(r):
                # Representative formal training has short official solutions; archive is a bounded guard/secondary signal.
                a=r['official_medium']['seconds']/ref['official_medium']['seconds']
                b=r['archive_1208']['seconds']/ref['archive_1208']['seconds']
                return a**.75*b**.25
            if (rank(rows)<.97*rank(best) and rows['official_medium']['seconds']<=1.10*best['official_medium']['seconds'] and
                max(r['peak_rss_bytes'] for r in rows.values())<7*GIB):
                current=profile;best=rows
        previous=best
    cache=trial('same_sequence_prefix_cache',{**current,'prefix_cache':True},(('archive_1208','archive',0),))['archive_1208']
    compare(ref['archive_1208'],cache)
    if cache['prefix_cache_hits']<1:raise ValueError('Repeat-prefix cache probe did not hit')
    original_long=trial('archive3346-baseline',BASELINE,(('archive_3346','archive',1),))['archive_3346']
    improved_long=(trial('archive3346-selected',current,(('archive_3346','archive',1),))['archive_3346']
                   if current!=BASELINE else original_long)
    compare(original_long,improved_long)
    if improved_long['peak_rss_bytes']>=int(7.25*GIB):raise MemoryError('Selected profile has inadequate headroom on archive')
    specs=tuple((f'official_{name}','train',i) for name,i in idx.items())
    smoke=trial('sft-preflight',current,specs)
    if not all(q['optimizer_completed'] and q['peak_rss_bytes']<int(7.25*GIB) for q in smoke.values()):raise RuntimeError('Formal profile did not pass all probes')
    if not smoke['official_short']['dense_ce_checked']:raise RuntimeError('Dense CE equivalence evidence missing')
    lengths=sorted(len(r['prompt'])+len(r['reply']) for r in train)
    supervised=[len(r['reply']) for r in train]
    estimate=statistics.median(r['seconds']/r['tokens'] for r in smoke.values())*sum(lengths)
    result=dict(status='passed',baseline=BASELINE,profile=current,experiments=completed,
        training_rows=len(train),assistant_tokens=sum(supervised),lengths=dict(min=lengths[0],p50=statistics.median(lengths),p90=lengths[int(.9*len(lengths))],max=lengths[-1]),
        estimated_train_compute_seconds=estimate,archive_before=original_long,archive_after=improved_long,
        cache_decision='Single full-sequence repeat upper bound only; distinct training questions never reuse a whole-sequence prefix in an epoch; disabled for training.',
        methodology='Full pre-existing positive trajectories for archive resource probes only; not ingested as SFT data. 128→256→512 and 8→32→64 OFAT. No forced larger groups/tiles; heavy probes use safety watchdog.')
    lines=['# 工程效率审计 V1：实测与推荐','',result['methodology'],'','| 配置 | 官方中等 (s) | 1208-token (s) | 峰值 RSS (GiB) |','|---|---:|---:|---:|']
    for x in completed:
        rows=x['results'];show=lambda key:f"{rows[key]['seconds']:.2f}" if key in rows else '—'
        lines.append(f"| {x['tag']} | {show('official_medium')} | {show('archive_1208')} | {max(r['peak_rss_bytes'] for r in rows.values())/GIB:.2f} |")
    lines+=['',f"3346-token 基线/推荐：{original_long['seconds']:.2f}s / {improved_long['seconds']:.2f}s；RSS {original_long['peak_rss_bytes']/GIB:.2f} / {improved_long['peak_rss_bytes']/GIB:.2f} GiB。",
        f"推荐：`{current}`。","冻结 512 条、1 epoch；短/中/长真实官方序列及短 dense-CE 已通过，不截断数据。",
        f"训练长度 {result['lengths']}；assistant tokens {sum(supervised)}，粗估纯训练计算 {estimate/3600:.2f} h（不含验证、生成、落盘与加载）。",result['cache_decision']]
    path=out/'PERFORMANCE.md';path.write_text('\n'.join(lines)+'\n',encoding='utf-8');io.immutable_json(target,result)
    return result
