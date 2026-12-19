#!/usr/bin/env python3
"""Summarize E4 per-depth PMU counters from real engine runs."""
import argparse, json, statistics, glob, os

def med(v): return statistics.median(v) if v else float('nan')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--files', nargs='+', default=['results/e4/pmu_engine_t32.jsonl', 'results/e4/pmu_engine_t16.jsonl'])
    ap.add_argument('--out-csv', default='results/e4/pmu_summary.csv')
    args = ap.parse_args()
    files = []
    for pat in args.files:
        files.extend(sorted(glob.glob(pat)))
    allrows = []
    for f in files:
        tag = os.path.basename(f).replace('.jsonl', '')
        groups = {}
        for line in open(f):
            if not line.strip(): continue
            r = json.loads(line)
            groups.setdefault((r['depth'], r['method']), []).append(r)
        out = []
        for (L, m), rs in sorted(groups.items()):
            row = dict(tag=tag, depth=L, method=m, n=len(rs))
            for k in ['ms_per_tok', 'cycles_per_tok', 'ipc', 'inst', 'l1d_refill',
                      'l2d_refill', 'll_miss_rd', 'll_miss_rd_per_tok', 'stall_backend',
                      'stall_per_tok', 'wall_ms']:
                vals = [r[k] for r in rs]
                row[k + '_med'] = med(vals)
            row['ll_per_kvtok'] = row['ll_miss_rd_per_tok_med'] / L if L else 0
            row['stall_frac'] = row['stall_per_tok_med'] / row['cycles_per_tok_med'] if row['cycles_per_tok_med_med' if False else 'cycles_per_tok_med'] else 0
            out.append(row)
            allrows.append(row)
        print(f'\n## {tag}\n')
        print('| L | method | n | ms/tok | cycles/tok | IPC | l2_refill/tok | LL_miss_rd/tok | LL/KVtok | stall_backend/tok | stall/cycles |')
        print('|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
        for r in out:
            print(f"| {r['depth']} | {r['method']} | {r['n']} | {r['ms_per_tok_med']:.2f} | {r['cycles_per_tok_med']/1e6:.2f}M | "
                  f"{r['ipc_med']:.3f} | {r['l2d_refill_med']/1e6:.3f}M | {r['ll_miss_rd_per_tok_med']/1e3:.1f}k | "
                  f"{r['ll_per_kvtok']/1e3:.2f}k | {r['stall_per_tok_med']/1e6:.2f}M | {r['stall_frac']*100:.1f}% |")
    keys = list(allrows[0].keys()) if allrows else []
    with open(args.out_csv, 'w') as fo:
        fo.write(','.join(keys) + '\n')
        for r in allrows:
            fo.write(','.join(str(r[k]) for k in keys) + '\n')

if __name__ == '__main__':
    main()
