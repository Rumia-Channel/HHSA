"""Measure static Oracle candidate overlap for hybrid full-attention layer groups."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

from hhsa.core.hierarchical_indexer import build_layer_search_schedule, estimate_hierarchical_scored_targets
from hhsa.core.oracle import OracleAttentionBackend, OracleConfig, build_oracle_selection_mask
from hhsa.eval.cross_layer_diag import compute_cross_layer_pair_metrics, summarize_metric_samples
from hhsa.eval.hybrid_quality import _load_corpus
from hhsa.eval.phase7_portability import HOSTS
from hhsa.utils.device import get_environment_info, set_seed
from hhsa.utils.run_log import save_json


def _select_documents(tokenizers, docs, length, per_domain):
    counts = Counter()
    selected = []
    for doc in docs:
        domain = doc['domain']
        if counts[domain] == per_domain:
            continue
        ids = {name: tokenizer.encode(doc['text'], add_special_tokens=False, truncation=True, max_length=length)
               for name, tokenizer in tokenizers.items()}
        if all(len(row) == length for row in ids.values()):
            selected.append(({key: doc[key] for key in ('doc_id', 'domain', 'text_sha256')}, ids))
            counts[domain] += 1
    if counts != {domain: per_domain for domain in ('en', 'ja', 'code')}:
        raise ValueError(f'Not enough common eligible dev documents: {counts}')
    return selected


@torch.inference_mode()
def _observe(host, model_dir, documents, device, length, r, k, c, stride, groups, extra_pairs=()):
    factory = AutoModelForCausalLM if host.remote_code else AutoModelForImageTextToText
    model = factory.from_pretrained(model_dir, local_files_only=True, trust_remote_code=host.remote_code,
                                    attn_implementation='eager', dtype=torch.bfloat16).eval().to(device)
    adapter = host.adapter()
    layers = adapter.full_attention_layers(model)
    schedules = {g: build_layer_search_schedule(layers, g) for g in groups}
    pairs = {(plan.leader_layer, lid) for schedule in schedules.values() for lid, plan in schedule.items()
             if plan.leader_layer != lid}
    valid = set(layers)
    for src, tgt in extra_pairs:
        if src == tgt or src not in valid or tgt not in valid:
            raise ValueError(f'Invalid extra pair {src}->{tgt}; both must be distinct full-attention layers {sorted(valid)}')
    pairs |= {(int(s), int(t)) for s, t in extra_pairs}
    values = {pair: {key: [] for key in ('jaccard', 'candidate_recall', 'mass_recall', 'direct_reuse_mass')}
              for pair in sorted(pairs)}
    configs = [OracleConfig('block_oracle_sum', budget, r) for budget in (k, c)]
    captured = {}

    def hook(layer, q_pos, k_pos, probs, mask, _selection):
        keep = (q_pos[0] >= c) & (q_pos[0] % stride == 0)
        if keep.any():
            q, a, valid = q_pos[:, keep], probs[:, keep], mask[:, keep]
            s, pool = (build_oracle_selection_mask(a, q, k_pos, valid, config, layer) for config in configs)
            captured.setdefault(layer, []).append((a[0], s[0], pool[0]))

    adapter.install(model)
    adapter.set_query_chunk_size(256)
    adapter.set_attention_backend(OracleAttentionBackend(OracleConfig('dense', k, r), teacher_hook=hook))
    try:
        for ids in documents:
            captured.clear()
            model(input_ids=torch.tensor([ids], device=device), use_cache=False, logits_to_keep=1)
            rows = {lid: tuple(torch.cat(tensors) for tensors in zip(*chunks, strict=True))
                    for lid, chunks in captured.items()}
            for src, tgt in values:
                _, s1, pool = rows[src]
                a2, s2, _ = rows[tgt]
                metrics = compute_cross_layer_pair_metrics(s_src=s1, s_tgt=s2, c_src=pool, a_tgt=a2,
                                                           eligible_mask=torch.ones(s1.shape[0], dtype=torch.bool, device=device))
                metrics['direct_reuse_mass'] = (a2 * s1).sum(dim=-1)
                for key, tensor in metrics.items():
                    values[src, tgt][key].extend(tensor.tolist())
    finally:
        adapter.uninstall(model)

    return {'full_attention_layers': list(layers), 'model_sha': host.revision,
            'pairs': {f'{src}->{tgt}': {key: summarize_metric_samples(v) for key, v in metrics.items()}
                      for (src, tgt), metrics in values.items()},
            'groups': {g: {'cost': estimate_hierarchical_scored_targets(len(layers), length, r, c, g),
                           'followers': [f'{p.leader_layer}->{lid}' for lid, p in schedule.items() if p.leader_layer != lid],
                           'metrics': {key: summarize_metric_samples([v for lid, p in schedule.items()
                                                                      if p.leader_layer != lid
                                                                      for v in values[p.leader_layer, lid][key]])
                                       for key in next(iter(values.values()))}}
                       for g, schedule in schedules.items()}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', choices=HOSTS, action='append',
                        help='Host to evaluate; repeat to compare (default: qwen35 and lfm3)')
    parser.add_argument('--model-root', type=Path, required=True)
    parser.add_argument('--corpus', type=Path, required=True, help='Frozen corpus directory; only dev is evaluated')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--docs-per-domain', type=int, default=2)
    parser.add_argument('--pair', action='append', default=[],
                        help='Extra leader->follower pair to measure (e.g. --pair 10:14); repeatable. '
                             'Both layers must be full-attention layers of the host. Measurement adds no GPU cost.')
    args = parser.parse_args()
    extra_pairs = []
    for spec in args.pair:
        try:
            src_s, tgt_s = spec.replace('->', ':').split(':')
            extra_pairs.append((int(src_s), int(tgt_s)))
        except ValueError:
            parser.error(f'--pair must look like 10:14 or 10->14, got {spec!r}')
    if args.docs_per_domain < 1 or not args.corpus.is_dir() or args.out.exists():
        parser.error('Requires a positive document count, frozen corpus directory and a new output path')
    length, r, k, c, stride, groups = 4096, 4, 512, 2048, 64, (2, 3, 4, 6)
    device = torch.device('cuda')
    set_seed(42)
    docs, provenance = _load_corpus(args.corpus, 'dev')
    hosts = {name: HOSTS[name] for name in (args.host or ('qwen35', 'lfm3'))}
    paths = {name: args.model_root / host.repo / host.revision for name, host in hosts.items()}
    tokenizers = {name: AutoTokenizer.from_pretrained(path, local_files_only=True) for name, path in paths.items()}
    selected = _select_documents(tokenizers, docs, length, args.docs_per_domain)
    result = dict(observation='static_dense', split='dev', corpus=provenance, environment=get_environment_info(device),
                  config=dict(length=length, block_size=r, token_budget=k, candidate_budget=c, stride=stride, groups=groups, extra_pairs=[list(p) for p in extra_pairs]),
                  documents=[doc for doc, _ in selected], hosts={})
    for name, host in hosts.items():
        result['hosts'][name] = _observe(host, paths[name], (ids[name] for _, ids in selected), device,
                                         length, r, k, c, stride, groups, extra_pairs=extra_pairs)
        print(f'{name}: {len(selected)} docs; groups {groups}', flush=True)
    save_json(args.out, result)


if __name__ == '__main__':
    main()
