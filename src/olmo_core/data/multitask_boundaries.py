"""Offline, source-aware CPT boundary targets. Never infer a Dolci task from its text."""
import re
import torch

_PATTERNS = {
    'contradiction': re.compile(r'(?m)^Claim [1-9][0-9]*:'),
    'nq': re.compile(r'(?m)^Document (?:\[[^\]\n]+\]|\(Title:)'),
    'outlier': re.compile(r'(?m)^Document (?:\[[^\]\n]+\]|\(Title:)'),
    'rerank': re.compile(r'(?m)^(?:\[ID: [^\]\n]+\] Document|Document \[[^\]\n]+\]|Passage \[[^\]\n]+\])'),
    'oolong': re.compile(r'(?m)^[^\n]*\|\|[^\n]*$'),
}


def boundary_token_indices(ids, output_mask, task, tokenizer):
    """First token of each task unit; special tokens and original IDs stay unchanged."""
    if len(ids) != len(output_mask):
        raise ValueError('output mask length mismatch')
    if task == 'dolci':
        return []
    pattern = _PATTERNS[task]
    text = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    if encoded['input_ids'] != list(ids):
        raise ValueError(f'{task}: tokenizer round-trip changed IDs')
    starts = {}
    for i, (start, end) in enumerate(encoded['offset_mapping']):
        if end > start:
            starts.setdefault(start, i)
    result = []
    for match in pattern.finditer(text):
        start = match.start()
        if start not in starts:
            raise ValueError(f'{task}: boundary not aligned to token start: {text[start:start+80]!r}')
        idx = starts[start]
        if not output_mask[idx]:
            result.append(idx)
    if not result:
        raise ValueError(f'{task}: no input boundaries detected')
    return result


def mask_cpt_boundaries(labels, output_mask, boundaries, ignore_index=-100):
    if boundaries.shape != labels.shape or output_mask.shape != labels.shape:
        raise ValueError('CPT boundary mask shape mismatch')
    shifted = torch.cat([boundaries[:, 1:].bool(), torch.zeros_like(boundaries[:, :1], dtype=torch.bool)], dim=1)
    return labels.masked_fill(shifted & ~output_mask, ignore_index)
