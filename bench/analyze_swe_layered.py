#!/usr/bin/env python3
"""Analyze layered SWE-agent replay results by context bucket."""
import argparse, json, statistics

def pct(v, q):
    if not v: return 0.0
    s = sorted(v)
    return s[min(len(s)-1, int(q*(len(s)-1)))]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--trace', default='results/swe_replay/trace_layered.jsonl')
    ap.add_argument('--outdir', default='results/swe_layered')
    ap.add_argument('--names', default='fused_r1,us_r1')
    args = ap.parse_args()
    smap = {}
    for line in open(args.trace):
        if line.strip():
            s = json.loads(line)
            smap[s['session_id']] = s.get('bucket', '')
    print('| config | bucket | n | TTFT p50 ms | TTFT p95 ms | ITL p50 ms | ITL p95 ms | ITL max ms | SLO pass % | goodput turns/h |')
    print('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for name in args.names.split(','):
        f = f'{args.outdir}/{name}.json'
        d = json.load(open(f))
        recs = d['records']
        for b in ['swe_short','swe_mid','swe_long','swe_xlong','ALL']:
            rs = recs if b == 'ALL' else [r for r in recs if smap.get(r['session_id']) == b]
            if not rs: continue
            ttft = [r['ttft_ms'] for r in rs]
            gaps = [g for r in rs for g in r['gaps_ms']]
            ok = [r for r in rs if r['ttft_ms']/1000.0 <= 10.0 and pct(r['gaps_ms'],0.95)/1000.0 <= 0.4]
            wall = d['summary']['wall_s']
            print(f"| {name} | {b} | {len(rs)} | {statistics.median(ttft):.0f} | {pct(ttft,0.95):.0f} | "
                  f"{statistics.median(gaps) if gaps else 0:.1f} | {pct(gaps,0.95):.1f} | {max(gaps) if gaps else 0:.1f} | "
                  f"{100.0*len(ok)/len(rs):.1f} | {len(ok)/wall*3600 if wall>0 else 0:.1f} |")

if __name__ == '__main__':
    main()
