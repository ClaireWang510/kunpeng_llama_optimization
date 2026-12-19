#!/usr/bin/env python3
"""Analyze E1 execution-strategy comparison and logits consistency."""
import argparse, glob, json, os, statistics
import numpy as np

def med(v): return statistics.median(v) if v else float('nan')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--meta', nargs='+', default=['results/e1/*_meta.jsonl'])
    ap.add_argument('--out-csv', default='results/e1/e1_summary.csv')
    ap.add_argument('--logits-dir', default='results/e1/logits')
    ap.add_argument('--no-logits', action='store_true')
    args = ap.parse_args()
    files = []
    for pat in args.meta: files.extend(sorted(glob.glob(pat)))
    groups = {}
    for f in files:
        tag = os.path.basename(f).replace('_meta.jsonl', '')
        for line in open(f):
            if not line.strip(): continue
            r = json.loads(line)
            if r.get('rc', 0) != 0: continue
            key = (tag, r['M'], r['strategy'])
            groups.setdefault(key, []).append(r)
    tags = sorted(set(k[0] for k in groups))
    strategies = []
    for k in groups:
        if k[2] not in strategies: strategies.append(k[2])
    rows = []
    for (tag, M, s), rs in sorted(groups.items()):
        times = [r['ms_per_tok'] for r in rs]
        walls = [r['wall_ms'] for r in rs]
        rows.append(dict(tag=tag, M=M, strategy=s, threads=rs[0]['threads'], B=rs[0]['B'], n=len(rs),
                         ms_per_tok_med=med(times), ms_per_tok_mean=statistics.mean(times),
                         ms_per_tok_stdev=statistics.stdev(times) if len(times) > 1 else 0.0,
                         wall_ms_med=med(walls), wall_ms_mean=statistics.mean(walls),
                         paths='|'.join(map(str, rs[-1]['path_counts']))))
    with open(args.out_csv, 'w') as fo:
        keys = ['tag','B','threads','M','strategy','n','ms_per_tok_med','ms_per_tok_mean','ms_per_tok_stdev','wall_ms_med','wall_ms_mean','paths']
        fo.write(','.join(keys)+'\n')
        for r in rows: fo.write(','.join(str(r[k]) for k in keys)+'\n')
    by = {}
    for r in rows:
        by.setdefault((r['tag'], r['M']), {})[r['strategy']] = r
    for tag in tags:
        print(f'\n## {tag}\n')
        strats = [s for s in ['U_N','U_F','S_N','S_S','P_N','P_F'] if any((tag,M,s) in groups for (t,M,s) in groups if t==tag)]
        print('| M | ' + ' | '.join(f'{s} ms/tok' for s in strats) + ' | best | best/U_F |')
        print('|---:|' + '---:|'*(len(strats)+2))
        for (t, M), d in sorted(by.items()):
            if t != tag: continue
            vals = [d[s]['ms_per_tok_med'] if s in d else float('nan') for s in strats]
            best = min((d[s]['ms_per_tok_med'], s) for s in d)
            uf = d.get('U_F', {}).get('ms_per_tok_med', float('nan'))
            print(f"| {M} | " + ' | '.join(f'{v:.2f}' for v in vals) + f" | {best[1]} ({best[0]:.2f}) | {best[0]/uf:.2f}x |")
        # speedups U_N/U_F and relative splits
        print('\n| M | U_N/U_F | S_S/U_F | P_F/U_F | P_N/U_N | best gain vs U_N |')
        print('|---:|---:|---:|---:|---:|---:|')
        for (t, M), d in sorted(by.items()):
            if t != tag: continue
            g = lambda a,b: d[a]['ms_per_tok_med']/d[b]['ms_per_tok_med'] if a in d and b in d else float('nan')
            best = min(d[s]['ms_per_tok_med'] for s in d)
            un = d['U_N']['ms_per_tok_med'] if 'U_N' in d else float('nan')
            print(f"| {M} | {g('U_N','U_F'):.2f}x | {g('S_S','U_F'):.2f}x | {g('P_F','U_F'):.2f}x | {g('P_N','U_N'):.2f}x | {(un/best-1)*100:.1f}% |")

    if not args.no_logits:
        print('\n## logits consistency vs U_N (last rep)')
        print('| tag | M | strategy | Top1 | maxabs | meanabs | KL mean |')
        print('|---|---:|---|---:|---:|---:|---:|')
        for f in sorted(glob.glob(os.path.join(args.logits_dir, '*_U_N_M*.bin'))):
            base = os.path.basename(f)
            tag = base[:-len('_U_N_M0.bin')] if False else base.split('_U_N_M')[0]
            M = int(base.split('_U_N_M')[1].split('.')[0])
            a = np.fromfile(f, dtype=np.float32)
            B = 2 if tag.startswith('b2_') else 5 if tag.startswith('b5_') else 8 if tag.startswith('b8_') else 4
            if len(a) % B: continue
            a = a.reshape(B, -1)
            for s in ['U_F','S_N','S_S','P_N','P_F']:
                fo = os.path.join(args.logits_dir, f'{tag}_{s}_M{M}.bin')
                if not os.path.exists(fo): continue
                b = np.fromfile(fo, dtype=np.float32)
                if len(b) != len(a)*a.shape[1]: continue
                b = b.reshape(B, -1)
                top1 = float((a.argmax(1) == b.argmax(1)).mean())
                diff = np.abs(a-b)
                pa = np.exp(a - a.max(1, keepdims=True)); pa /= pa.sum(1, keepdims=True)
                pb = np.exp(b - b.max(1, keepdims=True)); pb /= pb.sum(1, keepdims=True)
                kl = (pa*(np.log(np.maximum(pa,1e-30))-np.log(np.maximum(pb,1e-30)))).sum(1)
                print(f'| {tag} | {M} | {s} | {top1*100:.1f}% | {diff.max():.4f} | {diff.mean():.4f} | {kl.mean():.6f} |')

if __name__ == '__main__':
    main()
