#!/usr/bin/env python3
"""Analyze E2 mixed prefill/decode shape scans: timing, path coverage, and logits accuracy."""
import argparse, glob, json, os, statistics
import numpy as np

def med(v):
    return statistics.median(v) if v else float('nan')

def summarize_meta(files, out_csv):
    groups = {}
    for f in files:
        base = os.path.basename(f).replace('_meta.jsonl', '')
        for line in open(f):
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get('rc', 0) != 0:
                continue
            key = (base, r['M'], r['total_tokens'], r['method'])
            groups.setdefault(key, []).append(r)
    rows = []
    for (base, M, tok, m), rs in sorted(groups.items()):
        times = [r['ms_per_tok'] for r in rs]
        walls = [r['wall_ms'] for r in rs]
        pc = rs[-1]['path_counts']
        rows.append({
            'file': base, 'M': M, 'total_tokens': tok, 'method': m,
            'B': rs[0]['B'], 'n': len(rs), 'ms_per_tok_med': med(times),
            'ms_per_tok_mean': statistics.mean(times),
            'ms_per_tok_stdev': statistics.stdev(times) if len(times) > 1 else 0.0,
            'ms_per_tok_min': min(times), 'ms_per_tok_max': max(times),
            'wall_ms_med': med(walls), 'path_counts': '|'.join(map(str, pc)),
        })
    with open(out_csv, 'w') as fo:
        keys = ['file', 'B', 'M', 'total_tokens', 'method', 'n', 'ms_per_tok_med',
                'ms_per_tok_mean', 'ms_per_tok_stdev', 'ms_per_tok_min', 'ms_per_tok_max',
                'wall_ms_med', 'path_counts']
        fo.write(','.join(keys) + '\n')
        for r in rows:
            fo.write(','.join(str(r[k]) for k in keys) + '\n')
    # Markdown pivots
    by = {}
    for r in rows:
        by.setdefault((r['file'], r['M'], r['total_tokens']), {})[r['method']] = r
    print('| file | M | total_tok | Native ms/tok (n) | Fused ms/tok (n) | Compat ms/tok | Native/Fused | Fused paths |')
    print('|---|---:|---:|---:|---:|---:|---:|---|')
    for (base, M, tok), d in sorted(by.items()):
        a = d.get(0); b = d.get(2); c = d.get(4)
        sp = a['ms_per_tok_med'] / b['ms_per_tok_med'] if a and b else float('nan')
        print(f"| {base} | {M} | {tok} | {a['ms_per_tok_med']:.2f} ({a['n']}) | {b['ms_per_tok_med']:.2f} ({b['n']}) | "
              f"{c['ms_per_tok_med']:.2f} | {sp:.2f}x | {b['path_counts']} |" if a and b and c else
              f"| {base} | {M} | {tok} | {a['ms_per_tok_med']:.2f} ({a['n']}) | {b['ms_per_tok_med']:.2f} ({b['n']}) | - | {sp:.2f}x | {b['path_counts']} |" if a and b else '')
    return rows

def logits_check(logits_dir):
    out = []
    for f in sorted(glob.glob(os.path.join(logits_dir, '*_m0_M*.bin'))):
        base = os.path.basename(f)
        stem = base[:-4]
        prefix, mpart = stem.rsplit('_m0_M', 1)
        M = int(mpart)
        n_native_file = f
        native = np.fromfile(n_native_file, dtype=np.float32)
        for m in (2, 4):
            other = os.path.join(logits_dir, f'{prefix}_m{m}_M{M}.bin')
            if not os.path.exists(other):
                continue
            fused = np.fromfile(other, dtype=np.float32)
            if len(fused) != len(native):
                continue
            B = 4 if 'b8' not in prefix else 8
            if 'mixlong' in prefix:
                B = 4
            if len(native) % B:
                continue
            a = native.reshape(B, -1); b = fused.reshape(B, -1)
            top1 = float((a.argmax(1) == b.argmax(1)).mean())
            diff = np.abs(a - b)
            pa = np.exp(a - a.max(1, keepdims=True)); pa /= pa.sum(1, keepdims=True)
            pb = np.exp(b - b.max(1, keepdims=True)); pb /= pb.sum(1, keepdims=True)
            kl = (pa * (np.log(np.maximum(pa, 1e-30)) - np.log(np.maximum(pb, 1e-30)))).sum(1)
            out.append((prefix, M, m, B, top1, float(diff.max()), float(diff.mean()),
                        float(np.quantile(diff, 0.95)), float(kl.mean()), float(kl.max())))
    print('\n| prefix | M | method | B | Top1 match | maxabs(max) | meanabs | p95 abs | KL mean | KL max |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for r in out:
        print(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]*100:.1f}% | {r[5]:.4f} | {r[6]:.4f} | {r[7]:.4f} | {r[8]:.6f} | {r[9]:.6f} |")
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--meta', nargs='+', default=['results/e2/*_meta.jsonl'])
    ap.add_argument('--out-csv', default='results/e2/e2_summary.csv')
    ap.add_argument('--logits-dir', default='results/e2')
    ap.add_argument('--no-logits', action='store_true')
    args = ap.parse_args()
    files = []
    for pat in args.meta:
        files.extend(sorted(glob.glob(pat)))
    summarize_meta(files, args.out_csv)
    if not args.no_logits:
        for d in sorted(set([args.logits_dir] + sorted(glob.glob(os.path.join(args.logits_dir, 'logits_*'))))):
            if os.path.isdir(d):
                print(f'\n## logits: {d}')
                logits_check(d)

if __name__ == '__main__':
    main()
