"""Tokenizer-only offline V3 trace extraction and V4 stopping-policy shadow replay."""
import argparse
import hashlib
import os
from collections import Counter
from fractions import Fraction
from pathlib import Path
import re

from scripts import evaluate_thinking_sft as prior
from scripts import report_thinking_v3 as v3

OUT = prior.OUTPUTS / 'thinking_dynamic_stopping_v4_design'
MIN, MAX, STEP, HOLD, WINDOW = 384, 768, 16, 64, 256
NUM = r'[-−+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?'
EQ = re.compile(rf'(?<![\w.,])({NUM})\s*([+−–×x*÷/\-])\s*\$?\s*({NUM})\s*=\s*\$?\s*({NUM})(?![\d,]|\.\d)')
CUE = re.compile(r'(?i)\b(?:final (?:answer|result|total)|the answer|answer is|therefore|thus|so the (?:total|answer|result))\b|^\s*####')
CHECK = re.compile(r'(?i)\b(?:double[- ]check|re[- ]?read|check (?:the|my|if)|verify|sanity check|re[- ]?calculate|let.s check)\b')
REVISE = re.compile(r'(?i)\b(?:wait|actually|correction|instead|I was wrong|mistake|reconsider)\b')
PLAIN_MATH = re.compile(r'\\(?:times|cdot|div|\(|\)|\[|\])')


def value(s):
    if len(s) > 40:
        raise ValueError('numeric literal too long')
    return Fraction(s.replace(',', '').replace('−','-'))


def canonical_line(text):
    return ' '.join(re.findall(r'[\w]+|[+*/=−×÷-]', text.casefold()))


def events(text):
    """Accept only newline-committed lines; no use of gold, question or future IDs."""
    offset = 0
    seen = {}
    result = []
    previous = None
    for i, source in enumerate(text.split('\n')[:-1], 1):
        offset += len(source) + 1
        norm = PLAIN_MATH.sub(lambda m: {'\\times':'×','\\cdot':'×','\\div':'÷'}.get(m[0], ''), source)
        norm = norm.replace('**','').replace('$','').replace('`','')
        eqs = []
        candidates = []
        for m in EQ.finditer(norm):
            try:
                a,b,c = (value(m[k]) for k in (1,3,4)); op=m[2]
                actual = a+b if op=='+' else a-b if op in '-−–' else a*b if op in '*×x' else a/b
            except (ValueError, ZeroDivisionError):
                continue
            eqs.append({'text':m[0], 'result':str(c), 'arithmetic_valid':actual==c})
        cue = CUE.search(norm)
        if cue and len(norm) <= 240:
            part = norm[cue.end():]
            # Require one number after an answer cue, except a supported equation
            # whose final RHS is the only candidate chosen from that line.
            numbers = re.findall(rf'(?<![\w.]){NUM}(?![\w]|\.\d)', part)
            if len(numbers) == 1 or eqs and cue.start() < norm.find(eqs[-1]['text']):
                try:
                    candidates.append(eqs[-1]['result'] if eqs else str(value(numbers[0])))
                except ValueError:
                    pass
        key = canonical_line(norm)
        repeat = seen.get(key) if len(key.split()) >= 6 else None
        if len(key.split()) >= 6:
            seen.setdefault(key, i)
        change = bool(candidates and previous is not None and candidates[-1] != previous)
        if candidates:
            previous = candidates[-1]
        review = bool(CHECK.search(norm)); revision = bool(REVISE.search(norm))
        if eqs or candidates or repeat or review or revision:
            result.append(dict(line=i, observed_char_end=offset, excerpt=source, equations=eqs, candidates=candidates,
                               candidate_changed=change, review=review, revision_cue=revision, repeats_line=repeat))
    return result


def at_positions(rows, decode, limit):
    for row in rows:
        end = row['observed_char_end']
        full = decode(limit)[:end]
        lo, hi = 1, limit
        while lo < hi:
            m=(lo+hi)//2
            if decode(m).startswith(full): hi=m
            else: lo=m+1
        if not decode(lo).startswith(full) or decode(lo-1).startswith(full):
            raise ValueError('Not a verifiable tokenizer prefix endpoint')
        row['observed_token'] = lo
    return rows


def stable(rows, t):
    recent = [x for x in rows if t-WINDOW <= x['observed_token'] <= t]
    candidates = [x for x in recent if x['candidates']]
    if len(candidates) < 2: return None
    first,last = candidates[-2:]
    v = last['candidates'][0]
    if (first['candidates'][0] != v or last['observed_token']-first['observed_token'] < STEP
            or t-first['observed_token'] < HOLD or first['excerpt'].strip() == last['excerpt'].strip()
            or any(x['candidate_changed'] or x['revision_cue'] for x in recent if x['observed_token'] > first['observed_token'])):
        return None
    if not any(e['arithmetic_valid'] and e['result']==v for x in recent for e in x['equations']):
        return None
    return {'after_thinking_tokens': t, 'candidate':v, 'candidate_lines':[first['line'],last['line']]}


def policies(ids, text_events):
    # All archived A thinking IDs are contiguous; check at the caller.
    for t in range(MIN, min(MAX, len(ids))+1, STEP):
        decision = stable(text_events, t)
        if decision:
            return {**decision,'reason':'stable_candidate'}
    return {'after_thinking_tokens': MAX, 'reason':'fixed_fallback'} if len(ids)>=MAX else {'reason':'natural_or_short'}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root', type=Path, default=prior.OUTPUTS / 'thinking_termination_intervention_v3')
    cli.add_argument('--output', type=Path, default=OUT / 'trace_events.json')
    args = cli.parse_args()
    os.environ.update(prior.offline_env())
    from tokenizers import Tokenizer
    root = args.root
    report = v3.collect(root)
    config = report['configuration']
    path=prior.SNAPSHOT/'tokenizer.json'
    if hashlib.sha256(path.read_bytes()).hexdigest() != config['hashes']['snapshot']['tokenizer.json']:
        raise ValueError('Tokenizer fingerprint mismatch')
    tok=Tokenizer.from_file(str(path))
    if [tok.token_to_id(s) for s in ('<think>','</think>','<|im_end|>')] != [v3.OPEN,v3.CLOSE,v3.EOS]:
        raise ValueError('Marker mismatch')
    rows=[]
    for i,pair in enumerate(report['pairs']):
        a,b=(v3.read(root/'records'/f'{i:03d}-{arm}.json') for arm in ('A','B'))
        details={}
        for arm,record,span in (('A',a,'thinking'),('B',b,'final')):
            r=record['result']; ids=r[span+'_ids']; text=r[span+'_text']
            if not text and r['parse_error'] and arm=='B': text=r['raw_final_candidate_for_audit_only']
            def decode(n): return tok.decode(ids[:n], skip_special_tokens=False)
            if text!=decode(len(ids)) or not r['accounting_passed']:
                raise ValueError(f'{i}/{arm}: token-text identity')
            if arm=='A' and ids!=r['raw_generated_ids'][:len(ids)]:
                raise ValueError('A Thinking positions not contiguous')
            ev=at_positions(events(text),decode,len(ids))
            details[arm]={'span':span,'tokens':len(ids),'events':ev,'tail':text.split('\n')[-1],
                          'exact_block_repeat':r['repetition' if arm=='A' else 'final_exact_repetition']}
        ar=a['result']; a_ids=ar['thinking_ids']
        policy=policies(a_ids,details['A']['events'])
        # Check shadow replay against the actual prefix decoded at every online checkpoint.
        for t in range(MIN, min(MAX,len(a_ids))+1, STEP):
            def prefix_decode(n): return tok.decode(a_ids[:n], skip_special_tokens=False)
            live=at_positions(events(prefix_decode(t)),prefix_decode,t)
            if live != [x for x in details['A']['events'] if x['observed_token']<=t]:
                raise ValueError(f'{i}/{t}: offline events disagree with causal prefix')
        paired='B_only' if b['metrics']['primary'] and not a['metrics']['primary'] else 'both' if a['metrics']['primary'] and b['metrics']['primary'] else 'A_only' if a['metrics']['primary'] else 'neither'
        rows.append(dict(index=i,sample_id=a['sample']['sample_id'],paired=paired,details=details,shadow=policy,
                         B_missing=not b['result']['parse_error'] and b['result']['final_answer_produced'] and b['metrics']['explicit_prediction'] is None,
                         B_capped=b['result']['limit_hit']))
    summaries={}
    for group in ('B_only','neither','both','all'):
        selected=[r for r in rows if group=='all' or r['paired']==group]
        counts=Counter()
        for r in selected:
            ev=[x for x in r['details']['A']['events'] if x['observed_token']<=768]
            for k,v in dict(candidate=any(x['candidates'] for x in ev), equation=any(x['equations'] for x in ev),
                             checked_equation=any(e['arithmetic_valid'] for x in ev for e in x['equations']),
                             revision=any(x['candidate_changed'] for x in ev), revision_cue=any(x['revision_cue'] for x in ev),
                             review=any(x['review'] for x in ev),
                             repeated_line=any(x['repeats_line'] for x in ev), trigger=r['shadow']['reason']=='stable_candidate',
                             early_trigger=r['shadow']['reason']=='stable_candidate' and r['shadow']['after_thinking_tokens']<768).items():
                counts[k]+=bool(v)
        summaries[group]={'n':len(selected),**counts}
    prior.publish(args.output,dict(source_run_id=v3.digest(config), span_position='one-based span token by which entire newline-terminated line is visible; B final positions relative to final_ids',
                  trace_count=len(rows), source_hashes={k:hashlib.sha256((root/k).read_bytes()).hexdigest() for k in ('configuration.json','paired_results.json','semantic_audit_rescues.json')},
                  shadow_params={'min':MIN,'max':MAX,'step':STEP,'hold':HOLD,'window':WINDOW},summaries=summaries,records=rows))
    print(summaries)


if __name__=='__main__': main()
