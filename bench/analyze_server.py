#!/usr/bin/env python3
"""Summarize real llama-server mixed-load runs and scheduler request traces."""
import argparse, glob, json, os, statistics

def med(v): return statistics.median(v) if v else float('nan')

def pct(v, q):
    if not v: return float('nan')
    s = sorted(v)
    return s[min(len(s)-1, int(q*(len(s)-1)))]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='results/server')
    args = ap.parse_args()
    print('| config | reps | cold TTFT med ms | cold total med ms | warm TTFT med ms | warm ITL p50 med | ITL p95 med | ITL p99 med | ITL max med | >400ms items/req | SLO400 request pass | warm total med ms |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for f in sorted(glob.glob(os.path.join(args.dir, 'bench_*.json'))):
        name = os.path.basename(f)[len('bench_'):-len('.json')]
        data = json.load(open(f))
        cold_ttft, cold_tot, warm_ttft, p50, p95, p99, imax, warm_tot = [], [], [], [], [], [], [], []
        over_total, gaps_total, req_total, req_pass = 0, 0, 0, 0
        over_per_req = []
        for rep in data:
            c = rep['cold']; cold_ttft.append(c['ttft_ms']); cold_tot.append(c['total_ms'])
            for w in rep['warm']:
                warm_ttft.append(w['ttft_ms']); warm_tot.append(w['total_ms'])
                if w.get('tpot_p50_ms') is not None:
                    p50.append(w['tpot_p50_ms']); p95.append(w['itl_p95_ms']); p99.append(w['itl_p99_ms'])
                    imax.append(w['itl_max_ms'])
                    over_total += w['itl_over_400']; gaps_total += len(w['tpot_ms']); req_total += 1
                    req_pass += 1 if w['slo_400_ok'] else 0
                    over_per_req.append(w['itl_over_400'])
        print(f'| {name} | {len(data)} | {med(cold_ttft):.1f} | {med(cold_tot):.1f} | {med(warm_ttft):.1f} | '
              f'{med(p50):.1f} | {med(p95):.1f} | {med(p99):.1f} | {med(imax):.1f} | '
              f'{over_total}/{gaps_total} ({med(over_per_req):.1f}/req) | {req_pass}/{req_total} | {med(warm_tot):.1f} |')
    # Optional trace summary
    for f in sorted(glob.glob(os.path.join(args.dir, 'trace_*.jsonl'))):
        name = os.path.basename(f)[len('trace_'):-len('.jsonl')]
        rows = []
        for line in open(f):
            try: rows.append(json.loads(line))
            except Exception: pass
        if not rows: continue
        print(f'\n### trace {name}: {len(rows)} requests')
        print(f"  ttft med={med([r['ttft_ms'] for r in rows]):.1f} ms, prefill med={med([r['prefill_ms'] for r in rows]):.1f} ms, "
              f"gen med={med([r['gen_ms'] for r in rows]):.1f} ms, total med={med([r['total_ms'] for r in rows]):.1f} ms")

if __name__ == '__main__':
    main()
