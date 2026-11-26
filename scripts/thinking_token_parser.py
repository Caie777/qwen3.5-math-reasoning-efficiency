"""Fail-closed generated-ID thinking/final segmentation. No model imports.

Only final text following ONE valid </think> is passed to the existing answer
extractor. The caller must attest whether its actual prompt prefills <think>;
this default matches the checked Qwen thinking=True official chat template.
Thinking markers are verified tokenizer tokens, NOT assumed special tokens.
"""
from collections import Counter

SCHEMA_VERSION = 1
REPETITION_RULE = {
    'heuristic_only': True, 'ngram_tokens': 8, 'minimum_thinking_tokens': 32,
    'repeated_8gram_ratio_threshold': 0.5,
    'consecutive_block_min_tokens': 8, 'consecutive_block_max_tokens': 128,
    'consecutive_block_min_repeats': 3,
    'repeated_8gram_ratio_definition': 'duplicate sliding 8gram occurrences after first / all sliding 8grams',
    'no_semantic_or_nontermination_claim': True,
}


def _decode(tokenizer, ids):
    return tokenizer.decode(list(ids), skip_special_tokens=False, clean_up_tokenization_spaces=False)


def boundary_ids(tokenizer):
    """Resolve and round-trip actual marker IDs; refuse split/unknown tokens."""
    result = {}
    for name, text in [('open', '<think>'), ('close', '</think>')]:
        ids = tokenizer.encode(text, add_special_tokens=False)
        converted = tokenizer.convert_tokens_to_ids(text)
        if (len(ids) != 1 or type(ids[0]) is not int or converted != ids[0]
                or ids[0] == getattr(tokenizer, 'unk_token_id', None)
                or _decode(tokenizer, ids) != text):
            raise ValueError(f'Tokenizer does not expose one unambiguous round-trippable {text} ID')
        result[name] = ids[0]
    if result['open'] == result['close']:
        raise ValueError('Thinking boundary IDs collide')
    return result


def repetition_heuristic(thinking_ids):
    """Fixed token-only warning, not proof of semantic repetition or looping."""
    ids = list(thinking_ids)
    width = REPETITION_RULE['ngram_tokens']
    grams = [tuple(ids[i:i + width]) for i in range(max(0, len(ids) - width + 1))]
    duplicate = len(grams) - len(set(grams))
    ratio = duplicate / len(grams) if grams else 0.
    witness = None
    for block in range(8, min(128, len(ids) // 3) + 1):
        for start in range(len(ids) - 3 * block + 1):
            chunk = ids[start:start + block]
            if chunk == ids[start + block:start + 2 * block] == ids[start + 2 * block:start + 3 * block]:
                repeats = 3
                while ids[start + repeats * block:start + (repeats + 1) * block] == chunk:
                    repeats += 1
                witness = {'start_thinking_token': start, 'block_tokens': block, 'consecutive_repeats': repeats}
                break
        if witness:
            break
    enough = len(ids) >= REPETITION_RULE['minimum_thinking_tokens']
    return {'heuristic_only': True, 'rules': dict(REPETITION_RULE),
        'thinking_tokens_examined': len(ids), 'sliding_8gram_count': len(grams),
        'duplicate_8gram_occurrences': duplicate, 'repeated_8gram_ratio': ratio,
        'consecutive_block_witness': witness,
        'suspected_repetition': (enough and ratio >= .5) or witness is not None}


def parse_output(tokenizer, generated_ids, prompt_thinking_open=True, *, max_new_tokens=None,
                 eos_token_ids=None, extractor=None):
    """Parse only newly generated IDs; never pass prompt IDs or whole sequences.

    A bool prompt_thinking_open is a caller assertion about the real rendered
    prompt, not inferred from generated ordinary numbers/text. False requires
    the first generated token to be the verified <think> boundary. True rejects
    another generated open marker. All malformed boundary layouts suppress pred.

    Returned token_counts cover thinking/final/boundary/special and (only for
    invalid layouts) unparsed tokens, summing exactly to total. Whitespace after
    close counts as final tokens but cannot make final_answer_produced=True.
    final_answer_produced means nonempty final text, independently of numeric
    parseability, EOS termination or cap. 'completed' does not imply correct.
    """
    if extractor is None:
        from efficient_llm.evaluation import legacy_gsm8k as extractor
    if type(prompt_thinking_open) is not bool:
        raise TypeError('prompt_thinking_open must explicitly be boolean')
    if max_new_tokens is not None and (type(max_new_tokens) is not int or max_new_tokens <= 0):
        raise ValueError('max_new_tokens must be a positive integer or None')
    ids = list(generated_ids)
    if any(type(value) is not int or value < 0 for value in ids):
        raise ValueError('generated_ids must be nonnegative integer token IDs')
    markers = boundary_ids(tokenizer)
    if eos_token_ids is None:
        eos_token_ids = getattr(tokenizer, 'eos_token_id', None)
    if type(eos_token_ids) is int:
        eos_token_ids = [eos_token_ids]
    eos = set(eos_token_ids or [])
    if any(type(value) is not int or value < 0 for value in eos):
        raise ValueError('eos_token_ids must contain nonnegative integer IDs')
    special = set(getattr(tokenizer, 'all_special_ids', [])) | eos
    pad = getattr(tokenizer, 'pad_token_id', None)
    if pad is not None:
        special.add(pad)
    if set(markers.values()) & eos:
        raise ValueError('Thinking boundary IDs cannot also be EOS')
    state = 'thinking' if prompt_thinking_open else 'await_open'
    entered = prompt_thinking_open
    entered_evidence = [{'source': 'caller_prompt_prefill_assertion', 'prompt_thinking_open': True}] if entered else []
    errors, boundary_events = [], []
    groups = {key: [] for key in ('thinking', 'final', 'boundary', 'special', 'unparsed')}
    ended = False
    first_eos = None
    open_count, close_count = 0, 0
    for index, token in enumerate(ids):
        if token in markers.values():
            groups['boundary'].append(token)
            kind = 'open' if token == markers['open'] else 'close'
            boundary_events.append({'generated_index': index, 'kind': kind, 'token_id': token})
            if first_eos is not None:
                errors.append('thinking_boundary_after_eos')
            if kind == 'open':
                open_count += 1
                if state != 'await_open' or index != 0:
                    errors.append('duplicate_open_or_reopen_or_noninitial_open')
                else:
                    entered = True
                    entered_evidence.append({'source': 'generated_open_token', 'generated_index': index, 'token_id': token})
                    state = 'thinking'
            else:
                close_count += 1
                if state != 'thinking' or not entered:
                    errors.append('close_without_open_or_multiple_close')
                else:
                    state = 'final'
                    ended = True
            continue
        if token in special:
            groups['special'].append(token)
            if token in eos:
                if first_eos is None:
                    first_eos = index
            elif first_eos is None:
                # A generated pad/control/media token before EOS cannot silently
                # vanish into a supposedly ordinary final answer.
                errors.append('unexpected_special_token_before_eos')
            elif token != pad:
                errors.append('unexpected_special_token_after_eos')
            continue
        if first_eos is not None:
            errors.append('ordinary_text_after_eos')
            groups['unparsed'].append(token)
        elif state in ('thinking', 'final'):
            groups[state].append(token)
        else:
            groups['unparsed'].append(token)
            errors.append('not_entered_thinking')
    if not entered:
        errors.append('not_entered_thinking')
    errors = sorted(set(errors))
    valid = not errors
    thinking_text = _decode(tokenizer, groups['thinking'])
    final_candidate = _decode(tokenizer, groups['final'])
    final_produced = valid and ended and bool(final_candidate.strip())
    pred = extractor.extract_prediction(final_candidate) if final_produced else None
    status = 'parse_error' if errors else ('completed' if final_produced else 'unfinished')
    counts = {key: len(value) for key, value in groups.items()}
    counts['total'] = len(ids)
    accounted = sum(counts[key] for key in groups)
    assert accounted == counts['total']
    limit_hit = None if max_new_tokens is None else len(ids) >= max_new_tokens
    return {'schema_version': SCHEMA_VERSION, 'status': status, 'parse_error': bool(errors),
        'errors': errors, 'entered_thinking': entered, 'entered_thinking_evidence': entered_evidence,
        'prompt_thinking_open': prompt_thinking_open,
        'thinking_ended': ended and valid, 'observed_close_boundary': close_count > 0,
        'final_answer_produced': final_produced, 'final_parseable': final_produced and pred is not None,
        'pred': pred, 'normal_termination': first_eos is not None and valid,
        'termination_evidence': {'first_eos_generated_index': first_eos, 'accepted_eos_token_ids': sorted(eos),
            'normal_termination_requires_valid_layout': True},
        'limit_hit': limit_hit, 'max_new_tokens': max_new_tokens,
        'boundary_token_ids': markers, 'boundary_events': boundary_events,
        'generated_open_count': open_count, 'generated_close_count': close_count,
        'token_counts': counts, 'accounting_sum': accounted, 'accounting_passed': accounted == len(ids),
        'thinking_tokens': counts['thinking'], 'final_tokens': counts['final'],
        'boundary_tokens': counts['boundary'], 'special_tokens': counts['special'],
        'unparsed_tokens': counts['unparsed'], 'generated_tokens': len(ids),
        'thinking_ids': groups['thinking'], 'final_ids': groups['final'],
        'thinking_text': thinking_text,
        'final_text': final_candidate if valid and ended else '',
        'raw_final_candidate_for_audit_only': final_candidate,
        'raw_generated_text': _decode(tokenizer, ids),
        'prediction_source': 'existing extract_prediction(final_span_only)' if final_produced else None,
        'extraction_rule': extractor.EXTRACTION_RULE,
        'repetition': repetition_heuristic(groups['thinking'])}
