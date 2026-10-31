#!/usr/bin/env python3
"""Prepare fixed prompts and wrap the OFFICIAL vLLM streaming benchmark.

No custom load generator or token timing implementation. ShareGPT JSON is only
an input container; its first turn already contains the model's chat template.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import threading
import time
import urllib.request

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs/inference_optimization'
VLLM = 'vllm'
BASE_URL = 'http://127.0.0.1:8000'
os.environ.setdefault('HF_HOME', str(ROOT/'.cache/huggingface'))
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False)+'\n')


def http(path, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(BASE_URL+path, data=data,
                                 headers={'Content-Type':'application/json'})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=300) as resp:
        body = resp.read().decode()
    return json.loads(body) if not path.endswith('metrics') else body


def prepare():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(ROOT/'outputs/merged'))
    rng = random.Random(3407)
    def render(s):
        return tok.apply_chat_template([{'role':'user','content':s}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
    def length(s):
        return len(tok.encode(s, add_special_tokens=False))
    def pad(body, target):
        # ' note' is a one-token filler for this frozen tokenizer; verify, don't assume.
        while length(render(body)) < target:
            body += ' note'
        assert length(render(body)) == target, length(render(body))
        return render(body)
    standard=[]
    for i in range(20):
        a,b=rng.randint(11,89),rng.randint(2,9)
        body=(f'Request {i+1}. A school has {a} boxes with {b} pencils each. '
              'Compute the total number of pencils and explain the calculation briefly. '
              'Reference notes: multiplication counts equal groups; use arithmetic, '
              'keep units consistent, and provide the answer.')
        standard.append(pad(body,128))
    block=('Reference document: count equal groups by multiplication. '
           'Add contributions before subtracting costs. Keep all quantities in the same units. '
           'Use the supplied facts; do not invent missing values. Show a short calculation. ')
    shared=tok.decode(tok.encode(block*30,add_special_tokens=False)[:768],skip_special_tokens=False)
    prefix=[render(shared+f'\nQuestion {i}: What is {17+i} times 3? Answer briefly.') for i in range(21)]
    warm=pad('Unrelated warmup document about weather, gardens and transport. ',length(prefix[0]))
    token_lists=[tok.encode(s,add_special_tokens=False) for s in prefix]
    common=0
    for items in zip(*token_lists):
        if len(set(items)) != 1: break
        common += 1
    assert 640 <= common <= 1024
    assert max(map(length,prefix)) <= 1024
    def sharegpt(name,prompts):
        path=OUT/(name+'.sharegpt.json')
        if path.exists(): raise FileExistsError(path)
        save(path,[{'conversations':[{'from':'human','value':s},
                                     {'from':'gpt','value':'unused output placeholder'}]} for s in prompts])
        return {'file':str(path.relative_to(ROOT)), 'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                'count':len(prompts),'input_tokens':[length(s) for s in prompts]}
    meta={'seed':3407,'model':'outputs/merged','dtype':'bfloat16',
          'standard':sharegpt('standard',standard),
          'prefix_cold':sharegpt('prefix_cold',prefix[:1]),
          'prefix':sharegpt('prefix',prefix[1:]),
          'prefix_warmup_prompt':warm,'prefix_common_tokens':common,
          'prefix_output_budget':16,'standard_output_budget':32,
          'protocol':'Pre-rendered tokenizer chat template, enable_thinking=False; /v1/completions; ignore_eos, temperature=0. ShareGPT completion placeholders are never sent.'}
    save(OUT/'workload.json',meta)
    print(json.dumps({k:v for k,v in meta.items() if k!='prefix_warmup_prompt'},indent=2))


def run(args):
    import psutil
    meta=json.loads((OUT/'workload.json').read_text())
    env=os.environ.copy()
    env.update({'VLLM_TARGET_DEVICE':'cpu','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1',
                'OPENBLAS_NUM_THREADS':'1'})
    env.pop('VLLM_CPU_OMP_THREADS_BIND',None)
    # Official aiohttp client can honor inherited proxy settings; all requests
    # in this study are local, so never route an alternate loopback via proxy.
    for key in ['HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','http_proxy','https_proxy','all_proxy']:
        env.pop(key,None)
    env['NO_PROXY']=env['no_proxy']='127.0.0.1,localhost'
    base=OUT/args.label
    if Path(str(base)+'.json').exists(): raise FileExistsError(base)
    discovery=http('/v1/models')
    assert discovery['data'][0]['root']=='outputs/merged',discovery
    stop=threading.Event(); samples=[]
    def sample():
        while not stop.is_set():
            try:
                root=psutil.Process(args.server_pid); procs=[root]+root.children(recursive=True)
                rss=cpu=0
                for proc in procs:
                    try:
                        rss+=proc.memory_info().rss
                        t=proc.cpu_times(); cpu+=t.user+t.system
                    except psutil.Error: pass
                samples.append({'monotonic':time.perf_counter(),'rss_bytes':rss,'cpu_seconds':cpu})
            except psutil.Error: pass
            stop.wait(0.1)
    thread=threading.Thread(target=sample,daemon=True); thread.start()
    def official(suffix, dataset, count, budget, warmups):
        name=args.label+suffix
        assert hashlib.sha256((ROOT/dataset['file']).read_bytes()).hexdigest()==dataset['sha256']
        cmd=[str(VLLM),'bench','serve','--seed','0','--backend','openai','--base-url',BASE_URL,
             '--endpoint','/v1/completions','--model','mvp','--tokenizer','outputs/merged',
             '--dataset-name','sharegpt','--dataset-path',dataset['file'],
             '--sharegpt-output-len',str(budget),'--num-prompts',str(count),
             '--disable-shuffle','--no-oversample','--request-rate','inf',
             '--max-concurrency',str(args.concurrency),'--num-warmups',str(warmups),
             '--ready-check-timeout-sec','0','--ignore-eos','--temperature','0',
             '--extra-body','{"add_special_tokens":false}',
             '--percentile-metrics','ttft,tpot,itl,e2el','--metric-percentiles','50,90,95',
             '--save-result','--save-detailed','--result-dir',str(OUT.relative_to(ROOT)),
             '--result-filename',name+'.json']
        save(OUT/(name+'_command.json'),{'argv':cmd,'dataset_sha256':dataset['sha256'],
             'server_pid':args.server_pid,'client_threads':1,'client_proxy':'disabled; loopback only','model_source':'outputs/merged',
             'dtype':'bfloat16','workload':args.workload,'concurrency':args.concurrency})
        with (OUT/(name+'.log')).open('w') as log:
            subprocess.run(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=1800)
        result=json.loads((OUT/(name+'.json')).read_text())
        assert result['completed']==count,result
        assert result['output_lens']==[budget]*count,result['output_lens']
        assert all(not e for e in result['errors']),result['errors']
        print('COMPLETED',name,'count',count,'duration',result.get('duration'),flush=True)
        return result
    started=time.perf_counter()
    try:
        if args.workload=='prefix':
            # Warm kernels with an unrelated, equal-length document, not the shared prefix.
            warm=http('/v1/completions',{'model':'mvp','prompt':meta['prefix_warmup_prompt'],
                 'max_tokens':16,'temperature':0,'ignore_eos':True,'add_special_tokens':False})
            save(OUT/(args.label+'_unrelated_warmup.json'),warm)
            (OUT/(args.label+'_metrics_before_cold.txt')).write_text(http('/metrics'))
            official('_cold',meta['prefix_cold'],1,16,0)
            (OUT/(args.label+'_metrics_after_cold.txt')).write_text(http('/metrics'))
            official('',meta['prefix'],20,16,0)
            (OUT/(args.label+'_metrics_after_subsequent.txt')).write_text(http('/metrics'))
        else:
            official('',meta['standard'],20,32,2)
    finally:
        stop.set(); thread.join()
        elapsed=time.perf_counter()-started
        cpu=(samples[-1]['cpu_seconds']-samples[0]['cpu_seconds']) if len(samples)>1 else None
        save(OUT/(args.label+'_resources.json'),{
             'elapsed_including_client_init_warmup_seconds':elapsed,
             'peak_tree_rss_bytes':max((s['rss_bytes'] for s in samples),default=None),
             'mean_cpu_percent_one_logical_cpu_100':100*cpu/elapsed if cpu is not None else None,
             'sampling_interval_seconds':0.1,'sample_count':len(samples),
             'measurement_scope':'whole official CLI process including tokenizer init and warmup (prefix: cold+subsequent); not timed-only CPU utilization',
             'memory_caveat':'sum RSS of API server+descendants, shared pages may double-count, samples may miss peaks'})


def main():
    global VLLM, BASE_URL
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','run'])
    p.add_argument('--label')
    p.add_argument('--workload',choices=['standard','prefix'],default='standard')
    p.add_argument('--concurrency',type=int,choices=[1,2,4],default=1)
    p.add_argument('--server_pid',type=int)
    p.add_argument('--vllm', default=os.environ.get('VLLM_EXECUTABLE', 'vllm'))
    p.add_argument('--base_url', default='http://127.0.0.1:8000')
    args=p.parse_args()
    VLLM, BASE_URL = args.vllm, args.base_url
    OUT.mkdir(parents=True,exist_ok=True)
    if args.action=='prepare': prepare()
    else:
        if not args.label or not args.server_pid: p.error('run requires label and server_pid')
        run(args)


if __name__=='__main__': main()
