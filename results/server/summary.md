| config | reps | cold TTFT med ms | cold total med ms | warm TTFT med ms | warm ITL p50 med | ITL p95 med | ITL p99 med | ITL max med | >400ms items/req | SLO400 request pass | warm total med ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cap16_budget128 | 2 | 8409.1 | 8409.9 | 7246.1 | 92.4 | 1003.7 | 1217.5 | 1270.4 | 68/570 (11.0/req) | 0/6 | 26442.2 |
| cap16_nobudget | 1 | 5610.9 | 5611.7 | 8707.3 | 89.9 | 95.8 | 106.6 | 5518.2 | 4/285 (1.0/req) | 0/3 | 22737.5 |
| uncapped_budget128 | 2 | 6786.5 | 6787.4 | 6848.5 | 93.5 | 827.0 | 1062.2 | 1114.4 | 62/570 (10.0/req) | 0/6 | 23930.2 |
| uncapped_nobudget | 1 | 6176.4 | 6177.3 | 9202.2 | 91.0 | 100.2 | 106.9 | 6079.4 | 4/285 (1.0/req) | 0/3 | 23884.7 |

### trace cap16_budget128: 8 requests
  ttft med=7821.5 ms, prefill med=7739.9 ms, gen med=17699.6 ms, total med=26288.0 ms

### trace cap16_nobudget: 4 requests
  ttft med=7153.8 ms, prefill med=5603.9 ms, gen med=14030.2 ms, total med=22694.0 ms

### trace uncapped_budget128: 8 requests
  ttft med=6820.6 ms, prefill med=6693.2 ms, gen med=15849.5 ms, total med=23776.4 ms

### trace uncapped_nobudget: 4 requests
  ttft med=7684.2 ms, prefill med=5943.3 ms, gen med=14682.4 ms, total med=23842.1 ms
