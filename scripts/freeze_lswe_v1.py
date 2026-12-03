"""Freeze LSWE V1 from sealed, already-executed GSM8K Train archives."""
import hashlib
from collections import Counter
from pathlib import Path

from scripts import activation_analysis_v1 as aa
from scripts import freeze_weight_edit_v3 as v3
from scripts import weight_edit_assets as assets
from scripts import report_weight_edit_v1 as scoring

io=aa.store
ROOT=aa.ROOT.with_name('learnable_weight_editing_v1')


def severe(ids):
    # At least three adjacent verbatim periods of 128+ thinking tokens, in the tail.
    tail=ids[-768:]
    return any(tail[-3*j:-2*j]==tail[-2*j:-j]==tail[-j:] for j in range(128,min(256,len(tail)//3)+1))


def create():
    cfg,on=aa.source(); av=io.read_json(aa.ROOT/'plan.json'); excluded_dev=set(av['dev_ids'])
    if av['source_run_id']!=io.digest(cfg) or len(excluded_dev)!=16:raise ValueError('Wrong historical dev manifest')
    prev=v3.prior; v1,v2,scan,v5=prev.v1,prev.v2,prev.v3,prev.v5
    rows=v1.source_rows(v1.default_assets(v1.OLD)[0]); historic,_,_=prev.base.exclusions(rows,v1.OLD)
    author,_=prev.audited.audit(v3.ROOT/'author_cache',rows)
    first,_=v5.source_json(prev.base.OUTPUT,prev.audited.ORIGINAL)
    excluded=historic|author|{int(x['sample_id']) for x in first['samples']}|{int(x) for x in assets.ORDERED_IDS[1]['samples']}
    for ids in assets.ORDERED_IDS[2].values():excluded.update(ids)
    old3=io.read_json(v3.ROOT/'frozen.json')
    prior_union=old3['excluded_sha256']
    if v5.union_hash(excluded)!=prior_union:raise ValueError('Historical audit chain differs from V3')
    for m in ('on','off'):excluded.update(int(s['sample_id']) for s in old3[m])
    index=scan.CorpusIndex([v2.features(r['question']) for r in rows]); final=[]; reject_new=Counter()
    for i in prev.base.rank(range(len(rows)),'lswe_v1/new_holdout24/3407/'):
        if i in excluded:reject_new['excluded']+=1;continue
        row=rows[i]
        try:
            gt=v2.gt(row['answer']);v1.user_message(row['question'])
        except v1.Rejected:reject_new['invalid']+=1;continue
        if index.scan(i)['flagged_neighbors']:reject_new['lexical_overlap']+=1;continue
        final.append(dict(sample_id=str(i),**row,gt=gt))
        if len(final)==24:break
    if len(final)!=24:raise ValueError('Too few independent final rows')
    sources=[(v3.ROOT,'on',4096,on,('base','clc'))]
    v2root=v3.ROOT.with_name('weight_editing_reproduction_v2'); assets.validate_frozen(2,v2root/'frozen.json')
    sources.append((v2root,'on',4096,io.read_json(v2root/'frozen.json')['on'],('base','clc')))
    v1root=v3.ROOT.with_name('weight_editing_reproduction_v1');assets.validate_frozen(1,v1root/'frozen_audited.json')
    sources.append((v1root/'attempt-02','4096',4096,io.read_json(v1root/'frozen_audited.json')['samples_4096'],('base','astra','clc')))
    pool=[]; reasons=Counter(); count_sources=Counter()
    for root,stage,cap,samples,arms in sources:
        c=io.read_json(root/'configuration.json'); run=io.digest(c)
        for i,s in enumerate(samples):
            sid=s['sample_id']; original=rows[int(sid)]
            if sid in excluded_dev:reasons['activation_dev_excluded']+=1;continue
            if (s['question'],s['answer'],s['gt'])!=(original['question'],original['answer'],v2.gt(original['answer'])):raise ValueError('Not a pinned Train row')
            p=root/stage/'records'; receipt=io.read_json(p/f'{i:03d}-pair.json'); seen=[]
            for arm in arms:
                path=p/f'{i:03d}-{arm}.json'; r=io.read_json(path)
                if (r['run_id']!=run or r['sample']!=s or receipt['arms'][arm]!=io.digest(r) or
                    r['arm_sha256']!=io.digest({k:v for k,v in r.items() if k!='arm_sha256'})):raise ValueError('Archive seal mismatch')
                m=scoring.metrics(r,f'{root.name}/{i}/{arm}',cap)
                if not m['failed']:seen.append((arm,r,m,path))
            positives=[]; negatives=[]
            for arm,r,m,path in seen:
                z=r['result']; raw=z['raw_generated_ids']; typ=None
                if m['primary'] and m['valid_close']:
                    if severe(z['thinking_ids']):reasons['chosen_severe_contiguous_tail_repeat']+=1;continue
                    typ='strict_correct'; positives.append((arm,r,path,raw,typ))
                elif m['explicit_wrong_with_eos']:negatives.append((arm,r,path,raw,'wrong_eos'))
                elif m['limit_hit'] and not m['natural_eos'] and not m['explicit_correct']:negatives.append((arm,r,path,raw,'cap'))
            if not positives or not negatives:reasons['no_verified_pair']+=1;continue
            a=min(positives,key=lambda x:(len(x[3]),x[0])); b=min(negatives,key=lambda x:(x[4]!='wrong_eos',len(x[3]),x[0]))
            if a[1]['prompt_ids_sha256']!=b[1]['prompt_ids_sha256']:raise ValueError('Pair prompt mismatch')
            row=dict(sample=s,positive=a[3],negative=b[3],prompt_hash=a[1]['prompt_ids_sha256'],negative_type=b[4],
                source=root.parent.name if root.name=='attempt-02' else root.name,
                evidence=[dict(path=str(x[2].relative_to(io.ROOT)),sha256=hashlib.sha256(x[2].read_bytes()).hexdigest(),arm=x[0]) for x in (a,b)])
            pool.append(row);count_sources[row['source']]+=1
    selected=[]; ids=set(); stems=set()
    for p in sorted(pool,key=lambda p:(len(p['positive']),len(p['negative']),p['sample']['sample_id'])):
        sid=p['sample']['sample_id'];stem=v1.normalized_question(p['sample']['question'])
        if sid in ids or stem in stems:reasons['duplicate_id_or_stem']+=1;continue
        ids.add(sid);stems.add(stem);selected.append(p)
    # Reserve short and long training-validation examples without changing the split after smoke.
    train=[]; val=[]
    for i,p in enumerate(selected): (val if i%6==0 else train).append(p)
    if len(train)<4 or len(val)<2:raise ValueError('Not enough audited training/validation pairs')
    brief=lambda x:dict(n=len(x),negative_types=dict(Counter(p['negative_type'] for p in x)),positive_lengths=sorted(len(p['positive']) for p in x),negative_lengths=sorted(len(p['negative']) for p in x),sources=dict(Counter(p['source'] for p in x)))
    return dict(train=train,val=val,dev_ids=av['dev_ids'],dev_plan_sha256=aa.sha(aa.ROOT/'plan.json'),holdout=final,excluded=len(excluded),excluded_hash=v5.union_hash(excluded),
        audit=dict(training=brief(train),validation=brief(val),exclusions=dict(reasons),holdout_rejections=dict(reject_new),sources=dict(count_sources)))


if __name__=='__main__':
    data=create();io.immutable_json(ROOT/'frozen.json',data); print(data['audit'], 'holdout',len(data['holdout']),flush=True)
