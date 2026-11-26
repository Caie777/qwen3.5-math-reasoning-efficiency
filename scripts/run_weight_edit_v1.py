"""Durable, serial CPU reproduction of two public weight edits (no training)."""
import argparse
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from scripts import evaluate_thinking_sft as old
from scripts import intervene_thinking_v2 as scoring
from scripts import weight_edit_assets as inputs

ROOT = old.ROOT / 'outputs/weight_editing_reproduction_v1'
ARMS = ('base','astra','clc')
CAPS = {1024: ('samples',32,600), 4096: ('samples_4096',16,1800)}
OPEN, CLOSE, EOS = 248068, 248069, 248046
FROZEN = 'frozen_audited.json'


def data(root, cap):
    name,n,_ = CAPS[cap]
    rows = old.read_json(root/FROZEN)[name]
    if len(rows) != n or len({s['sample_id'] for s in rows}) != n:
        raise ValueError(f'Expected {n} distinct frozen samples')
    return rows


def path(root, cap, i, arm):
    return root/str(cap)/'records'/f'{i:03d}-{arm}.json'


def verify(row, config, cap, index, arm, sample):
    want = dict(run_id=old.digest(config),cap=cap,index=index,arm=arm,sample=sample)
    if any(row.get(k)!=v for k,v in want.items()) or row['arm_sha256']!=old.digest({k:v for k,v in row.items() if k!='arm_sha256'}):
        raise ValueError(f'Durable identity mismatch: {cap}/{index}/{arm}')
    return row


def seal_pairs(root, cfg, cap):
    count = 0
    for i,s in enumerate(data(root,cap)):
        paths = {a:path(root,cap,i,a) for a in ARMS}
        rows = {a:verify(old.read_json(f),cfg,cap,i,a,s) for a,f in paths.items() if f.is_file()}
        pair = path(root,cap,i,'pair')
        if len(rows) != len(ARMS):
            if pair.exists(): raise ValueError('Pair receipt inconsistent with durable arms')
            continue
        if len({v['prompt_ids_sha256'] for v in rows.values()}) != 1:
            raise ValueError(f'Prompt identity mismatch on {cap}/{i}')
        old.immutable_json(pair,dict(index=i,cap=cap,sample_id=s['sample_id'],run_id=old.digest(cfg),
                    arms={k:old.digest(v) for k,v in rows.items()}))
        count += 1
    return count


def worker(root,cfg,cap,arm,smoke,edit_assets=None):
    patches = edit_assets or root
    os.environ.update(old.offline_env())
    import psutil
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer,StoppingCriteria,StoppingCriteriaList
    parser, extractor = old.legacy_parser()
    common = old.runtime_common()
    from scripts import weight_edit_astra, weight_edit_clc
    if common.BASE_MODEL_REVISION!=old.REVISION or common.math_prompt('')!=old.PROMPT_SUFFIX:
        raise ValueError('Base or historical prompt mismatch')
    common.configure_runtime(4,3407)
    process=psutil.Process()
    def resource_stop():
        vm=psutil.virtual_memory()
        return process.memory_info().rss>=vm.total*old.MEMORY_FRACTION or vm.available<old.MIN_AVAILABLE
    if resource_stop(): raise MemoryError('Insufficient memory before load')
    rows=data(root,cap)
    if smoke: rows=rows[:1]
    pending=[]
    for i,s in enumerate(rows):
        if extractor.extract_ground_truth(s['answer'])!=s['gt']: raise ValueError('Frozen answer integrity error')
        f=path(root,cap,i,arm)
        if f.is_file(): verify(old.read_json(f),cfg,cap,i,arm,s)
        else: pending.append((i,s,f))
    if not pending: return
    started=time.perf_counter()
    with common.MemoryMonitor() as mem:
        tok=AutoTokenizer.from_pretrained(str(old.SNAPSHOT),local_files_only=True,trust_remote_code=False)
        if tok.eos_token_id!=EOS or tok.pad_token_id is None or parser.boundary_ids(tok)!={'open':OPEN,'close':CLOSE}:
            raise ValueError('Unexpected tokenizer contract')
        model=AutoModelForCausalLM.from_pretrained(str(old.SNAPSHOT),dtype=torch.float32,attn_implementation='sdpa',
                     local_files_only=True,trust_remote_code=False).to('cpu').eval()
        if arm=='astra': audit=weight_edit_astra.apply(model, edit_dir=patches/'astra')
        elif arm=='clc': audit=weight_edit_clc.apply(model, spec_path=patches/'clc/clc_sel.json')
        else: audit=None
        for conf in (model.config,model.generation_config): conf.eos_token_id,conf.pad_token_id=EOS,tok.pad_token_id
        if model.generation_config.forced_eos_token_id is not None or model.generation_config.forced_bos_token_id is not None:
            raise ValueError('Unexpected forced output in generation config')
        if not all(p.device.type=='cpu' and p.dtype==torch.float32 for p in model.parameters()):
            raise ValueError('Expected all model parameters CPU FP32')
    loaded=time.perf_counter()-started
    if resource_stop(): raise MemoryError('Insufficient memory after load')
    old.publish(root/str(cap)/'loads'/f'{time.time_ns()}-{arm}.json',dict(arm=arm,cap=cap,smoke=smoke,run_id=old.digest(cfg),
                load_seconds=loaded,memory=mem.as_dict(),edit=audit))
    old.CAP['on']=cap  # Parsing/accounting only; does not alter model.
    wall=CAPS[cap][2]
    for i,s,f in pending:
        start=time.perf_counter()
        if resource_stop(): raise MemoryError('Insufficient memory before decoding')
        prompt=common.math_prompt(s['question'])
        text=tok.apply_chat_template([{'role':'user','content':prompt}],tokenize=False,add_generation_prompt=True,enable_thinking=True)
        if not text.endswith('<|im_start|>assistant\n<think>\n'):
            raise ValueError('Thinking template mismatch')
        inputs=tok(text,return_tensors='pt',add_special_tokens=False)
        original=inputs['input_ids'][0].tolist()
        start_gen=time.perf_counter()
        class Budget(StoppingCriteria):
            reason=None
            checked=0.
            def __call__(self, input_ids, scores, **kwargs):
                dt=time.perf_counter()-start_gen
                if dt>=wall: self.reason='wall_timeout'
                if dt-self.checked>=.5:
                    self.checked=dt
                    if resource_stop(): self.reason='resource_stop'
                return torch.full((input_ids.shape[0],),self.reason is not None,dtype=torch.bool)
        budget=Budget()
        ids=None
        with common.MemoryMonitor() as memory, torch.inference_mode():
            seq=model.generate(**inputs,max_new_tokens=cap,do_sample=False,num_beams=1,use_cache=True,
                               eos_token_id=EOS,pad_token_id=tok.pad_token_id,stopping_criteria=StoppingCriteriaList([budget]))[0].tolist()
        elapsed=time.perf_counter()-start_gen
        if budget.reason=='resource_stop': raise MemoryError('Insufficient memory during decoding')
        ids=seq[len(original):]
        if seq[:len(original)]!=original or not 0<len(ids)<=cap or EOS in ids[:-1]:
            raise ValueError('Generation identity/budget violation')
        if budget.reason or (len(ids)<cap and ids[-1]!=EOS):
            result=metrics=None
            error={'kind':budget.reason or 'unexpected_stop','raw_generated_ids':ids}
        else:
            result=old.score(tok,ids,'on',s['gt'],EOS,None,parser,extractor)
            metrics=scoring.score_record(result,s['gt'],extractor,False)
            error=None
        row=dict(index=i,arm=arm,cap=cap,sample=s,run_id=old.digest(cfg),result=result,metrics=metrics,error=error,
                 seconds=elapsed,tokens_per_second=len(ids)/elapsed,end_to_end_seconds=time.perf_counter()-start,
                 memory=memory.as_dict(),prompt_ids_sha256=old.digest(original))
        row['arm_sha256']=old.digest(row)
        old.publish(f,row)
        print(f'{cap} {i:03d} {arm} tokens={len(ids)} error={error is not None} seconds={elapsed:.2f}',flush=True)
        if error is not None and smoke: raise RuntimeError('Smoke did not stop within its protocol')


def reuse_base_smoke(root, cfg, previous):
    """Import one already completed Base call after an edit-only startup repair."""
    prior = old.read_json(previous/'configuration.json')
    if {k for k in cfg if cfg[k]!=prior.get(k)}!={'hashes'} or set(prior)!=set(cfg):
        raise ValueError('Recovery changed the experiment contract')
    a,b=cfg['hashes'],prior['hashes']
    if set(a)!=set(b) or {k for k in a if a[k]!=b[k]}!={'runner','astra_code'}:
        raise ValueError('Recovery changed more than the runner and Astra binding')
    if (previous/'smoke.json').exists() or any(path(previous,1024,0,a).exists() for a in ('astra','clc','pair')):
        raise ValueError('Expected original attempt to contain only the Base smoke')
    source=path(previous,1024,0,'base')
    row=verify(old.read_json(source),prior,1024,0,'base',data(root,1024)[0])
    if row['error'] is not None: raise ValueError('Original Base smoke failed')
    old.immutable_json(root/'base_smoke_import.json',dict(source=str(source),source_digest=old.digest(row),original_run_id=row['run_id']))
    row['run_id']=old.digest(cfg)
    row.pop('arm_sha256')
    row['arm_sha256']=old.digest(row)
    old.immutable_json(path(root,1024,0,'base'),row)


def configuration(root, *, portable=False, edit_assets=None):
    patches = edit_assets or root
    if not portable and not all((patches/x).is_file() for x in ('astra/WEIGHT_AUDIT.json','clc/WEIGHT_AUDIT.json')):
        raise ValueError('Weight fidelity audits must both be published before execution')
    if portable:
        inputs.validate_frozen(1, root/FROZEN, portable=True)
    stages={cap:data(root,cap) for cap in CAPS}
    source={x['sample_id']:x for x in stages[1024]}
    if not all(source.get(x['sample_id'])==x for x in stages[4096]): raise ValueError('Diagnostic rows are not exact subset')
    protocol = root/'PROTOCOL.md'
    if portable and not protocol.is_file():
        protocol = inputs.PROTOCOL
    assets=dict(frozen=root/FROZEN,protocol=protocol,model=old.SNAPSHOT,
                runner=Path(__file__),parser=old.PARSER,legacy_common=old.COMMON,legacy_extractor=old.EXTRACTOR,
                astra_code=old.ROOT/'scripts/weight_edit_astra.py',clc_code=old.ROOT/'scripts/weight_edit_clc.py',
                astra_assets=patches/'astra',clc_assets=patches/'clc',scorer=Path(scoring.__file__),evaluator=Path(old.__file__))
    if portable:
        assets.update(input_helper=Path(inputs.__file__), scorer_v1=Path(scoring.v1.__file__))
    hashes,assert_sealed=old.inventory(assets)
    if portable:
        inputs.validate_portable_inputs(hashes, assets, 1)
    cfg=dict(revision=old.REVISION,frozen_file=FROZEN,frozen_sha256=hashes['frozen'][FROZEN],arms=list(ARMS),
              budgets={str(k):dict(questions=n,wall_seconds=wall) for k,(_,n,wall) in CAPS.items()},hashes=hashes,
              prompt_suffix=old.PROMPT_SUFFIX,decoding=dict(inputs.DECODING),
              runtime_versions={k:importlib.metadata.version(k) for k in inputs.VERSIONS})
    if portable:
        cfg['input_profile'] = 'public_portable_v1'
    return cfg, assert_sealed, stages


def orchestration(root,resume,reuse_from=None,*,portable=False,edit_assets=None):
    root_fd=os.open(root,os.O_RDONLY|os.O_DIRECTORY)
    try:
        fcntl.flock(root_fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        _locked_run(root, resume, reuse_from, portable, edit_assets, root_fd)
    finally:
        os.close(root_fd)


def _locked_run(root,resume,reuse_from,portable,edit_assets,root_fd):
    target=root/'configuration.json'
    if target.exists()!=resume or (root/'4096/runtime.json').exists():
        raise ValueError('Resume flag or completed run mismatch')
    cfg, assert_sealed, stages = configuration(root, portable=portable, edit_assets=edit_assets)
    if resume and old.read_json(target) != cfg:
        raise ValueError('Run identity differs; use the original tool and assets to resume a historical run')
    old.immutable_json(target,cfg)
    if reuse_from is not None: reuse_base_smoke(root,cfg,reuse_from)
    def child(cap,arm,smoke=False):
        assert_sealed()
        cmd=[sys.executable,'-s','-B','-u','-m','scripts.run_weight_edit_v1','--root',str(root),'--worker',arm,'--cap',str(cap)]
        if edit_assets is not None: cmd.extend(['--edit-assets', str(edit_assets)])
        if smoke: cmd.append('--smoke')
        subprocess.run(cmd,check=True,env=inputs.worker_env(old),cwd=old.ROOT,pass_fds=(root_fd,))
        assert_sealed()
        seal_pairs(root,cfg,cap)
    smoke_path=root/'smoke.json'; first=stages[1024][0]
    if not smoke_path.exists():
        for arm in ARMS: child(1024,arm,True)
        for arm in ARMS:
            r=verify(old.read_json(path(root,1024,0,arm)),cfg,1024,0,arm,first)
            if r['error'] is not None: raise RuntimeError('Smoke contains execution error')
    old.immutable_json(smoke_path,dict(passed=True,run_id=old.digest(cfg),sample_id=first['sample_id']))
    print('SMOKE PASSED: starting/continuing paired 1024 then 4096',flush=True)
    for cap,(_,n,_) in CAPS.items():
        runtime=root/str(cap)/'runtime.json'
        if runtime.exists():
            if old.read_json(runtime)['run_id']!=old.digest(cfg) or seal_pairs(root,cfg,cap)!=n:
                raise ValueError('Existing completed stage does not match')
            continue
        start=time.perf_counter()
        for arm in ARMS: child(cap,arm)
        count=seal_pairs(root,cfg,cap)
        if count!=n: raise ValueError('Incomplete stage')
        old.publish(runtime,dict(status='complete',cap=cap,run_id=old.digest(cfg),paired_questions=count,
                                 completing_session_seconds=time.perf_counter()-start))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--reuse-base-from',type=Path,help='original failed attempt; import completed Base smoke only')
    p.add_argument('--worker',choices=ARMS)
    p.add_argument('--cap',type=int,choices=CAPS)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--portable', action='store_true', help='fresh public run profile; not an archive resume')
    p.add_argument('--edit-assets', type=Path, help='patch directory (or WEIGHT_EDIT_ASSETS)')
    p.add_argument('--preflight', action='store_true', help='verify local input identity; no inference or writes')
    a=p.parse_args(); root=a.root.resolve()
    patches = inputs.asset_root(a.edit_assets, inputs.DEFAULT_ASSETS if a.portable else root)
    if a.portable and not a.preflight and root.is_relative_to(ROOT.resolve()):
        p.error('Portable runs must use a fresh --root outside the historical archive')
    try:
        if a.worker:
            if a.cap is None or a.resume or a.reuse_base_from or a.preflight or a.portable or (a.smoke and a.cap!=1024):
                p.error('Bad internal worker arguments')
            worker(root,old.read_json(root/'configuration.json'),a.cap,a.worker,a.smoke,patches)
        elif a.cap is not None or a.smoke or (a.preflight and (a.resume or a.reuse_base_from)) or (a.portable and a.reuse_base_from):
            p.error('Incompatible worker, resume or preflight options')
        elif a.preflight:
            cfg, _, _ = configuration(root, portable=a.portable, edit_assets=patches)
            print(json.dumps({'status':'inputs_verified_no_inference', 'configuration':cfg}, indent=2))
        else:
            orchestration(root,a.resume,a.reuse_base_from.resolve() if a.reuse_base_from else None,
                          portable=a.portable,edit_assets=patches)
    except (OSError, ValueError, ImportError) as exc:
        p.exit(2, f'error: {exc}\n')


if __name__=='__main__': main()
