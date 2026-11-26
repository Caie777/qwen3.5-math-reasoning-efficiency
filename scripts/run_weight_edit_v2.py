"""V2: offline Base/CLC paired evaluation, durable serial blocks."""
import argparse
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from scripts import evaluate_thinking_sft as old
from scripts import intervene_thinking_v2 as scoring
from scripts import weight_edit_assets as inputs

ROOT = old.ROOT / 'outputs/weight_editing_reproduction_v2'
ARMS = ('base', 'clc')
MODES = {'on': (32, 4096, 1800), 'off': (16, 256, 300)}
BLOCK = 4
EOS = 248046
NUM = re.compile(r'(?<![\w.,])(?:[+−-]?(?:[0-9][0-9,]*(?:\.[0-9]+)?|\.[0-9]+)(?:[ \t]*/[ \t]*[0-9]+)?)(?!\w)')


def location(tok, ids, text, end):
    """Find the 1-based end token by decoding prefixes; reject ambiguous alignment."""
    def part(n):
        s = tok.decode(ids[:n], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        if not text.startswith(s):
            raise ValueError('non-prefix decoding')
        return s
    lo, hi = 0, len(ids)
    while lo+1 < hi:
        mid = (lo+hi)//2
        if len(part(mid)) >= end:
            hi = mid
        else:
            lo = mid
    if not len(part(hi-1)) < end <= len(part(hi)):
        raise ValueError('span alignment failed')
    return hi


def numeric_evidence(tok, result, metrics, gt, extractor):
    ids, text = result['raw_generated_ids'], result['raw_generated_text']
    first = submit = distance = None
    status = 'measured'
    try:
        for m in NUM.finditer(text):
            if extractor.normalize_number(m[0].rstrip(',')) == gt:
                first = location(tok, ids, text, m.end()-len(m[0])+len(m[0].rstrip(',')))
                break
        if metrics['explicit_prediction'] is not None:
            final = result['final_text']; matches = list(scoring.NUMERIC_LINE.finditer(final))
            if len(matches)!=1 or not final or text.count(final)!=1:
                raise ValueError('ambiguous final alignment')
            submit = location(tok, ids, text, text.index(final)+matches[0].end(1))
            if metrics['explicit_correct'] and first is not None and first <= submit:
                distance = submit-first
    except ValueError:
        first = submit = distance = None
        status = 'unaligned'
    return dict(first_correct_numeric_token=first, explicit_numeric_token=submit,
                correct_to_submission_tokens=distance, first_correct_numeric_is_proxy=True,
                numeric_alignment_status=status)


def record_path(root, mode, i, arm):
    return root/mode/'records'/f'{i:03d}-{arm}.json'


def existing(root, cfg, mode, i, arm, sample):
    f = record_path(root, mode, i, arm)
    if not f.is_file(): return None
    row = old.read_json(f)
    expected = dict(run_id=old.digest(cfg), index=i, arm=arm, sample=sample, mode=mode, cap=MODES[mode][1])
    if any(row.get(k)!=v for k,v in expected.items()) or row['arm_sha256']!=old.digest({k:v for k,v in row.items() if k!='arm_sha256'}):
        raise ValueError(f'Durable identity mismatch: {f}')
    return row


def seal(root, cfg, mode, i, sample):
    rows = {a:existing(root,cfg,mode,i,a,sample) for a in ARMS}
    p = record_path(root,mode,i,'pair')
    if not all(rows.values()):
        if p.exists(): raise ValueError('Pair is missing its original arms')
        return False
    if len({x['prompt_ids_sha256'] for x in rows.values()})!=1:
        raise ValueError(f'Divergent prompts in {mode}/{i}')
    old.immutable_json(p, dict(index=i,cap=MODES[mode][1],mode=mode,sample_id=sample['sample_id'],run_id=old.digest(cfg),
                              arms={a:old.digest(x) for a,x in rows.items()}))
    return True


def worker(root, cfg, mode, arm, indices, smoke, edit_assets=None):
    from scripts.run_weight_edit_v1 import ROOT as v1_root

    patches = edit_assets or v1_root
    os.environ.update(old.offline_env())
    import psutil
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer,StoppingCriteria,StoppingCriteriaList
    parser, extractor = old.legacy_parser()
    common = old.runtime_common()
    from scripts import weight_edit_clc
    if common.BASE_MODEL_REVISION!=old.REVISION or common.math_prompt('')!=old.PROMPT_SUFFIX:
        raise ValueError('V1 base or prompt contract mismatch')
    common.configure_runtime(4,3407)
    p = psutil.Process()
    def pressure():
        vm=psutil.virtual_memory()
        return p.memory_info().rss >= vm.total*old.MEMORY_FRACTION or vm.available<old.MIN_AVAILABLE
    if pressure(): raise MemoryError('Resource guard before load')
    start=time.perf_counter()
    with common.MemoryMonitor() as load_mem:
        tok=AutoTokenizer.from_pretrained(str(old.SNAPSHOT), local_files_only=True, trust_remote_code=False)
        if parser.boundary_ids(tok)!={'open':248068,'close':248069} or tok.eos_token_id!=EOS or tok.pad_token_id is None:
            raise ValueError('Tokenizer contract mismatch')
        model=AutoModelForCausalLM.from_pretrained(str(old.SNAPSHOT),dtype=torch.float32,attn_implementation='sdpa',local_files_only=True,trust_remote_code=False).to('cpu').eval()
        edit=weight_edit_clc.apply(model, spec_path=patches/'clc/clc_sel.json') if arm=='clc' else None
        for conf in (model.config,model.generation_config): conf.eos_token_id,conf.pad_token_id=EOS,tok.pad_token_id
        g=model.generation_config
        if any(getattr(g,k,None) is not None for k in ('forced_eos_token_id','forced_bos_token_id','max_time','stop_strings')):
            raise ValueError('Unexpected extra generation intervention')
        if any(x.device.type!='cpu' or x.dtype!=torch.float32 for x in model.parameters()):
            raise ValueError('Expected CPU FP32')
    if pressure(): raise MemoryError('Resource guard after load')
    if not smoke:
        old.publish(root/mode/'loads'/f'{time.time_ns()}-{arm}.json',dict(run_id=old.digest(cfg),mode=mode,arm=arm,indices=indices,
                    seconds=time.perf_counter()-start,memory=load_mem.as_dict(),edit=edit))
    samples=([dict(sample_id='smoke', question='Ada has 7 pencils and gives away 2. How many remain?', answer='#### 5', gt='5')]
             if smoke else old.read_json(root/'frozen.json')[mode])
    cap=12 if smoke else MODES[mode][1]
    old.CAP[mode]=cap
    for i in indices:
        s=samples[i]; start=time.perf_counter()
        if extractor.extract_ground_truth(s['answer'])!=s['gt']:raise ValueError('Frozen gold mismatch')
        if not smoke and existing(root,cfg,mode,i,arm,s) is not None: continue
        if pressure(): raise MemoryError('Resource guard before generation')
        chat=tok.apply_chat_template([{'role':'user','content':common.math_prompt(s['question'])}],tokenize=False,
                                     add_generation_prompt=True,enable_thinking=(mode=='on'))
        ending='<think>\n' if mode=='on' else '<think>\n\n</think>\n\n'
        if not chat.endswith('<|im_start|>assistant\n'+ending):raise ValueError('Historical template mismatch')
        inputs=tok(chat,return_tensors='pt',add_special_tokens=False)
        prompt=inputs['input_ids'][0].tolist(); gen=time.perf_counter()
        class Guard(StoppingCriteria):
            reason=None
            checked=0.
            def __call__(self,input_ids,scores,**kwargs):
                elapsed=time.perf_counter()-gen
                if elapsed>=MODES[mode][2]: self.reason='wall_timeout'
                if elapsed-self.checked>=.5:
                    self.checked=elapsed
                    if pressure(): self.reason='resource_stop'
                return torch.full((input_ids.shape[0],),self.reason is not None,dtype=torch.bool)
        guard=Guard()
        with common.MemoryMonitor() as mem, torch.inference_mode():
            seq=model.generate(**inputs,max_new_tokens=cap,do_sample=False,num_beams=1,use_cache=True,
                eos_token_id=EOS,pad_token_id=tok.pad_token_id,stopping_criteria=StoppingCriteriaList([guard]))[0].tolist()
        elapsed=time.perf_counter()-gen; ids=seq[len(prompt):]
        if seq[:len(prompt)]!=prompt or not 0<len(ids)<=cap or EOS in ids[:-1]:raise ValueError('Generation identity/budget mismatch')
        reason=guard.reason or ('unexpected_stop' if len(ids)<cap and ids[-1]!=EOS else None)
        if reason=='resource_stop':raise MemoryError('Resource guard during generation')
        if reason:
            result=metrics=None
            error=dict(kind=reason,raw_generated_ids=ids,raw_generated_text=tok.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False))
        else:
            result=old.score(tok,ids,mode,s['gt'],EOS,None,parser,extractor)
            metrics=scoring.score_record(result,s['gt'],extractor,False)
            metrics.update(numeric_evidence(tok,result,metrics,s['gt'],extractor)); error=None
        if smoke:
            if error: raise RuntimeError('Smoke generation did not complete')
            print(f'SMOKE {arm} {mode}: {len(ids)} tokens; CPU FP32; prompt={old.digest(prompt)}',flush=True)
            continue
        row=dict(index=i,cap=cap,mode=mode,arm=arm,sample=s,run_id=old.digest(cfg),prompt_ids_sha256=old.digest(prompt),
                 result=result,metrics=metrics,error=error,seconds=elapsed,end_to_end_seconds=time.perf_counter()-start,
                 tokens_per_second=len(ids)/elapsed,memory=mem.as_dict())
        row['arm_sha256']=old.digest(row)
        old.publish(record_path(root,mode,i,arm),row)
        seal(root,cfg,mode,i,s)
        print(f'COMMIT {mode} {i+1:02d}/{len(samples)} {arm} tokens={len(ids)} seconds={elapsed:.2f} error={reason}',flush=True)


def configuration(root, *, portable=False, edit_assets=None):
    from scripts import report_weight_edit_v2, report_weight_edit_v1, weight_edit_clc, run_weight_edit_v1
    v1 = run_weight_edit_v1.ROOT
    patches = edit_assets or v1
    frozen = root/'frozen.json'
    freeze_hash = inputs.validate_frozen(2, frozen, portable=portable)
    rows = old.read_json(frozen)
    all_ids = []
    for mode,(n,_,_) in MODES.items():
        if len(rows[mode]) != n: raise ValueError('Frozen count mismatch')
        all_ids.extend(x['sample_id'] for x in rows[mode])
    if len(set(all_ids)) != sum(n for n,_,_ in MODES.values()): raise ValueError('Frozen IDs not disjoint')
    protocol = root/'PROTOCOL.md'
    if portable and not protocol.is_file():
        protocol = inputs.PROTOCOL
    assets = dict(frozen=frozen,protocol=protocol,model=old.SNAPSHOT,
                  runner=Path(__file__),reporter=Path(report_weight_edit_v2.__file__),
                  reporter_v1=Path(report_weight_edit_v1.__file__),report_shared=Path(report_weight_edit_v1.shared.__file__),
                  parser=old.PARSER,legacy_common=old.COMMON,legacy_extractor=old.EXTRACTOR,
                  clc_code=Path(weight_edit_clc.__file__),clc_assets=patches/'clc',scorer=Path(scoring.__file__),evaluator=Path(old.__file__))
    if portable:
        assets.update(input_helper=Path(inputs.__file__), scorer_v1=Path(scoring.v1.__file__))
    else:
        reference = v1/'attempt-02/configuration.json'
        if not reference.is_file():
            raise FileNotFoundError(f'Historical V1 configuration unavailable: {reference}; use --portable for a fresh run')
        source = old.read_json(reference)
    hashes,unchanged=old.inventory(assets)
    if portable:
        inputs.validate_portable_inputs(hashes, assets, 2)
        versions = {k:importlib.metadata.version(k) for k in inputs.VERSIONS}
        decoding = dict(inputs.DECODING)
    else:
        for k in ('model','parser','legacy_common','legacy_extractor','clc_code','clc_assets','scorer','evaluator'):
            if hashes[k]!=source['hashes'][k]:
                raise ValueError(f'V1 audited asset mismatch: {k}; use original code for historical resume or --portable for a fresh run')
        versions={k:importlib.metadata.version(k) for k in source['runtime_versions']}
        if versions!=source['runtime_versions']:raise ValueError('V1 dependency versions changed')
        decoding = source['decoding']
    cfg = dict(revision=old.REVISION,arms=list(ARMS),block=BLOCK,frozen_sha256=freeze_hash,
               budgets={k:dict(questions=n,cap=c,wall_seconds=w) for k,(n,c,w) in MODES.items()},
               prefix_equivalence='trajectory_only',hashes=hashes,runtime_versions=versions,
               decoding=decoding,prompt_suffix=old.PROMPT_SUFFIX)
    if portable:
        cfg['input_profile'] = 'public_portable_v1'
    return cfg, unchanged


def orchestrate(root, resume, smoke, *, portable=False, edit_assets=None):
    from scripts import report_weight_edit_v2 as report
    fd=os.open(root,os.O_RDONLY|os.O_DIRECTORY)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg,unchanged=configuration(root,portable=portable,edit_assets=edit_assets)
        conf=root/'configuration.json'; frozen=old.read_json(root/'frozen.json')
        if not smoke:
            if (root/'complete.json').exists():raise ValueError('Already completed')
            if conf.exists()!=resume:raise ValueError('Existing config requires --resume; missing config requires fresh start')
            if resume and old.read_json(conf) != cfg:
                raise ValueError('Run identity differs; use the original tool and assets to resume a historical run')
            old.immutable_json(conf,cfg)
            print(f'RUN {old.digest(cfg)} resume={resume}; Thinking On before Off; prefix=trajectory_only',flush=True)
        def child(mode,arm,idx):
            unchanged()
            cmd=[sys.executable,'-s','-B','-u','-m','scripts.run_weight_edit_v2','--root',str(root),'--worker',arm,'--mode',mode,'--indices',','.join(map(str,idx))]
            if edit_assets is not None: cmd.extend(['--edit-assets', str(edit_assets)])
            if smoke:cmd.append('--smoke')
            subprocess.run(cmd,check=True,env=inputs.worker_env(old),cwd=old.ROOT,pass_fds=(fd,))
            unchanged()
        if smoke:
            for mode in MODES:
                for a in ARMS: child(mode,a,[0])
            return
        for mode,(n,cap,_) in MODES.items():
            for offset in range(0,n,BLOCK):
                block=range(offset,min(offset+BLOCK,n))
                for i in block:seal(root,cfg,mode,i,frozen[mode][i])
                for a in ARMS:
                    pending=[i for i in block if existing(root,cfg,mode,i,a,frozen[mode][i]) is None]
                    if pending:child(mode,a,pending)
            if not all(seal(root,cfg,mode,i,s) for i,s in enumerate(frozen[mode])):raise ValueError('Incomplete paired mode')
            old.immutable_json(root/mode/'runtime.json',dict(status='complete',mode=mode,cap=cap,run_id=old.digest(cfg),paired_questions=n))
            print(f'MODE COMPLETE {mode} {n}/{n}',flush=True)
        summary=report.collect(root)
        report.publish_idempotent(root,[('paired_results.json',json.dumps(summary,indent=2,ensure_ascii=False,allow_nan=False)+'\n'),
                                        ('SUMMARY.md',report.markdown(summary))])
        old.immutable_json(root/'complete.json',dict(status='complete',run_id=old.digest(cfg),on=32,off=16))
    finally: os.close(fd)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--resume',action='store_true');p.add_argument('--smoke',action='store_true')
    p.add_argument('--worker',choices=ARMS);p.add_argument('--mode',choices=MODES);p.add_argument('--indices')
    p.add_argument('--portable',action='store_true',help='fresh public run profile; not an archive resume')
    p.add_argument('--edit-assets',type=Path,help='patch directory (or WEIGHT_EDIT_ASSETS)')
    p.add_argument('--preflight',action='store_true',help='verify local input identity; no inference or writes')
    a=p.parse_args();root=a.root.resolve()
    from scripts.run_weight_edit_v1 import ROOT as v1_root
    patches = inputs.asset_root(a.edit_assets, inputs.DEFAULT_ASSETS if a.portable else v1_root)
    if a.portable and not a.preflight and root.is_relative_to(ROOT.resolve()):
        p.error('Portable runs must use a fresh --root outside the historical archive')
    try:
        if a.worker:
            if not a.mode or not a.indices or a.resume or a.preflight or a.portable:
                p.error('Invalid internal worker arguments')
            cfg={} if a.smoke else old.read_json(root/'configuration.json')
            worker(root,cfg,a.mode,a.worker,[int(i) for i in a.indices.split(',')],a.smoke,patches)
        elif a.mode or a.indices or (a.smoke and a.resume) or (a.preflight and (a.resume or a.smoke)):
            p.error('Invalid orchestration arguments')
        elif a.preflight:
            cfg, _ = configuration(root, portable=a.portable, edit_assets=patches)
            print(json.dumps({'status':'inputs_verified_no_inference','configuration':cfg}, indent=2))
        else:
            orchestrate(root,a.resume,a.smoke,portable=a.portable,edit_assets=patches)
    except (OSError, ValueError, ImportError) as exc:
        p.exit(2, f'error: {exc}\n')


if __name__=='__main__': main()
