"""V5 paired format-prefill experiment, offline assets only."""
import argparse
import fcntl
import importlib.metadata
import os
from pathlib import Path
import time

from scripts import evaluate_thinking_sft as prior
from scripts import intervene_thinking_v1 as v1
from scripts import intervene_thinking_v2 as v2

ROOT = prior.OUTPUTS/'thinking_final_submission_v5'
FORMAT = '#### '
ARMS = ('P','B','C')


def branch_prefix(ids, format_ids, arm):
    if not ids or len(ids)>768 or v1.OPEN in ids or any(x in ids[:-1] for x in (v1.CLOSE,v1.EOS)):
        raise ValueError('Invalid common Thinking trajectory')
    if ids[-1] == v1.EOS:
        return ids, [], False
    forced = ids[-1] != v1.CLOSE
    if forced and len(ids)!=768:
        raise ValueError('No close and stopped short of 768')
    extra = format_ids if arm=='C' else []
    return ids + ([v1.CLOSE] if forced else []) + extra, extra, forced


def checkpoint(root, samples, run_id, context, execute):
    streak=0
    for i,s in enumerate(samples):
        prompt, prompt_identity = context(s)
        pair={}
        for arm in ARMS:
            path=root/'records'/f'{i:03d}-{arm}.json'
            identity=dict(index=i,arm=arm,sample=s,run_id=run_id,**prompt_identity)
            if path.exists():
                row=prior.read_json(path)
                if any(row.get(k)!=v for k,v in identity.items()) or row['arm_sha256']!=prior.digest({k:v for k,v in row.items() if k!='arm_sha256'}):
                    raise ValueError(f'Invalid durable arm {path}')
            else:
                row={**identity,**execute(arm,prompt,pair.get('P'),s)}
                row['arm_sha256']=prior.digest(row)
                prior.publish(path,row)
                print(f'{i:03d} {arm} {s["sample_id"]} seconds={row["seconds"]:.2f} primary={(row.get("metrics") or {}).get("primary")} error={row["error"]}',flush=True)
            pair[arm]=row
        prior.immutable_json(root/'records'/f'{i:03d}-pair.json',dict(index=i,sample_id=s['sample_id'],arms={k:prior.digest(v) for k,v in pair.items()}))
        failure=any(pair[k]['error'] for k in ARMS)
        streak=streak+1 if failure else 0
        if i<2 and failure or streak>=3:
            raise RuntimeError('Smoke failed or three consecutive execution errors')
        if i==1:
            prior.immutable_json(root/'smoke.json',dict(passed=True,run_id=run_id,sample_ids=[s['sample_id'] for s in samples[:2]]))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--stage',type=int,choices=(16,64),default=16)
    cli.add_argument('--resume',action='store_true')
    args=cli.parse_args()
    os.environ.update(prior.offline_env())
    import torch
    import psutil
    from transformers import AutoModelForCausalLM,AutoTokenizer,StoppingCriteria,StoppingCriteriaList
    parser,extractor=prior.legacy_parser()
    common = prior.runtime_common()
    root=ROOT/f'stage{args.stage}'
    lock=os.open(root,os.O_RDONLY|os.O_DIRECTORY)
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if args.stage==64 and prior.read_json(ROOT/'stage16/gate.json').get('advance') is not True:
        raise ValueError('Stage 64 not authorized by exploration gate')
    frozen=root/'frozen.json'
    samples=prior.read_json(frozen)['samples']
    history=prior.read_json(prior.OUTPUTS/'thinking_termination_intervention_v4/configuration.json')
    assets=dict(frozen=frozen,snapshot=prior.SNAPSHOT,parser=prior.PARSER,legacy_common=Path(common.__file__),
                legacy_extractor=Path(extractor.__file__),runner=Path(__file__),scorer=Path(v2.__file__),
                evaluator=Path(prior.__file__),protocol=ROOT/'PROTOCOL.md')
    hashes,seal=prior.inventory(assets)
    for k in ('snapshot','parser','legacy_common','legacy_extractor','scorer'):
        if hashes[k]!=history['hashes'][k]: raise ValueError(f'V4 asset mismatch {k}')
    versions={k:importlib.metadata.version(k) for k in history['runtime_versions']}
    if (len(samples)!=args.stage or len({s['sample_id'] for s in samples})!=args.stage
        or any(extractor.extract_ground_truth(s['answer'])!=s['gt'] for s in samples)
        or versions!=history['runtime_versions'] or common.math_prompt('')!=prior.PROMPT_SUFFIX):
        raise ValueError('Frozen samples, runtime or prompt mismatch')
    tok=AutoTokenizer.from_pretrained(str(prior.SNAPSHOT),local_files_only=True,trust_remote_code=False)
    format_ids=tok.encode(FORMAT,add_special_tokens=False)
    def decode(ids): return tok.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
    if (parser.boundary_ids(tok)!={'open':v1.OPEN,'close':v1.CLOSE} or tok.eos_token_id!=v1.EOS
        or tok.pad_token_id is None or not format_ids or set(format_ids)&set(tok.all_special_ids)
        or decode(format_ids)!=FORMAT or decode([v1.CLOSE]+format_ids)!='</think>'+FORMAT):
        raise ValueError('Prefix, close and EOS token contract mismatch')
    cfg=dict(model='Qwen/Qwen3.5-0.8B',revision=prior.REVISION,adapter=None,cap=1024,thinking=True,
             stage=args.stage,sample_ids=[s['sample_id'] for s in samples],hashes=hashes,runtime_versions=versions,
             decode=history['decoding'],thinking_cap=768,close_id=v1.CLOSE,eos_id=v1.EOS,format_text=FORMAT,
             format_ids=format_ids,gate_rule='C primary gain >=1 and C wrong+EOS net increment <=1, no execution errors',
             smoke='first two pairs checked for execution/identity only; no quality gate')
    target=root/'configuration.json'
    if target.exists()!=args.resume or (root/'runtime.json').exists():
        raise ValueError('Resume flag or completed-run state mismatch')
    prior.immutable_json(target,cfg)
    common.configure_runtime(4,3407)
    started=time.perf_counter()
    process=psutil.Process()
    def memory_stop():
        vm=psutil.virtual_memory()
        return process.memory_info().rss>=.9*vm.total or vm.available<512*2**20
    if memory_stop(): raise MemoryError('Not enough RAM')
    model=AutoModelForCausalLM.from_pretrained(str(prior.SNAPSHOT),local_files_only=True,trust_remote_code=False,
                            dtype=torch.float32,attn_implementation='sdpa').to('cpu').eval()
    for conf in (model.config,model.generation_config):
        conf.eos_token_id,conf.pad_token_id=v1.EOS,tok.pad_token_id
    if any(p.dtype!=torch.float32 or p.device.type!='cpu' for p in model.parameters()):
        raise ValueError('Unexpected dtype/device')
    load_seconds=time.perf_counter()-started

    def context(s):
        seal()
        prompt=common.math_prompt(s['question'])
        chat=tok.apply_chat_template([{'role':'user','content':prompt}],tokenize=False,add_generation_prompt=True,enable_thinking=True)
        if not chat.endswith('<|im_start|>assistant\n<think>\n'): raise ValueError('Wrong Thinking template')
        p=tok(chat,add_special_tokens=False)['input_ids']
        return p,dict(prompt_ids_sha256=prior.digest(p),rendered_chat_sha256=prior.digest(chat),prompt_sha256=prior.digest(prompt))

    def generate(conditioning, cap, stops):
        if memory_stop(): raise MemoryError('Resource gate before decoding')
        start=time.perf_counter()
        x=torch.tensor([conditioning],dtype=torch.long)
        class Budget(StoppingCriteria):
            reason=None
            def __call__(self,input_ids,scores,**kwargs):
                if memory_stop(): self.reason='resource_stop'
                elif time.perf_counter()-start>=prior.WALL: self.reason='wall_timeout'
                return torch.full((input_ids.shape[0],),self.reason is not None,dtype=torch.bool)
        limit=Budget()
        with torch.inference_mode(),common.MemoryMonitor() as monitor:
            seq=model.generate(input_ids=x,attention_mask=torch.ones_like(x),max_new_tokens=cap,do_sample=False,
                   num_beams=1,use_cache=True,eos_token_id=stops,pad_token_id=tok.pad_token_id,
                   stopping_criteria=StoppingCriteriaList([limit]))[0].tolist()
        suffix=seq[len(conditioning):]
        if seq[:len(conditioning)]!=conditioning or not 0<len(suffix)<=cap:
            raise ValueError('Original ID identity/budget violation')
        if limit.reason=='resource_stop': raise MemoryError('Resource gate during decoding')
        error=limit.reason or ('unexpected_stop' if suffix[-1] not in stops and len(suffix)!=cap else None)
        return suffix,time.perf_counter()-start,monitor.as_dict(),error

    def execute(arm,p,common_row,s):
        seal()
        blank=dict(seconds=0.,memory=None,error=None)
        initial=time.perf_counter()
        try:
            if arm=='P':
                ids,seconds,mem,error=generate(p,768,[v1.EOS,v1.CLOSE])
                stop='eos' if ids[-1]==v1.EOS else 'natural_close' if ids[-1]==v1.CLOSE else 'thinking_cap'
                return dict(ids=ids,text=decode(ids),stopped=stop,forced_close=stop=='thinking_cap',seconds=seconds,memory=mem,
                            error={'kind':error} if error else {'kind':'malformed_thinking'} if v1.OPEN in ids else None)
            state=dict(**blank,result=None,metrics=None,branch_prefix=None,injected_format_ids=[],actual_new_decodes=0,
                       full_pipeline_seconds=None)
            if common_row['error']: return {**state,'error':{'kind':'blocked_by_common'}}
            prefix,extra,forced=branch_prefix(common_row['ids'],format_ids,arm)
            if extra and not decode(prefix).endswith('</think>'+FORMAT):
                raise ValueError('Tokenizer joining changed format prefix')
            suffix,seconds,mem,error=([],0.,None,None) if prefix[-1]==v1.EOS else generate(p+prefix,1024-len(prefix),[v1.EOS])
            ids=prefix+suffix
            state.update(seconds=seconds,memory=mem,branch_prefix=prefix,injected_format_ids=extra,
                         actual_new_decodes=len(suffix),full_pipeline_seconds=common_row['seconds']+seconds)
            if error: return {**state,'error':{'kind':error},'aborted_generated_ids':ids}
            r=prior.score(tok,ids,'on',s['gt'],v1.EOS,None,parser,extractor)
            metrics=v2.score_record(r,s['gt'],extractor,False)
            if forced:
                for k in ('strict','strict_correct','normal_termination'): r.pop(k)
                metrics.update(autonomous_close_position=None,early_wrong=False)
            eos=metrics['natural_eos']; pred=metrics['explicit_prediction']
            auton=bool(__import__('re').search(r'(?m)^\s*####',decode(suffix)))
            metrics.update(forced_close=forced,injected_format=bool(extra),autonomous_format=auton,
                           explicit_wrong_with_eos=eos and pred is not None and pred!=s['gt'])
            return {**state,'result':r,'metrics':metrics}
        except RuntimeError as exc:
            if any(x in str(exc).lower() for x in ('out of memory','alloc','evaluation input changed')): raise
            return {**blank,'ids':[],'result':None,'metrics':None,'seconds':time.perf_counter()-initial,
                    'error':{'kind':'generation_exception','message':str(exc)[:600]}}

    stamp=root/'sessions'/f'{time.time_ns()}.json'
    try:
        checkpoint(root,samples,prior.digest(cfg),context,execute)
    finally:
        prior.publish(stamp,dict(load_seconds=load_seconds,wall_seconds=time.perf_counter()-started,
                              paired_questions=len(list((root/'records').glob('*-pair.json')))))
    sessions=sorted((root/'sessions').glob('*.json'))
    prior.publish(root/'runtime.json',dict(paired_questions=args.stage,sessions=[p.name for p in sessions],
                  cumulative_session_wall_seconds=sum(prior.read_json(p)['wall_seconds'] for p in sessions)))
    os.close(lock)


if __name__=='__main__': main()
