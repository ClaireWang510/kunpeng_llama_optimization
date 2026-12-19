| config | reps | cold TTFT med ms | cold total med ms | warm TTFT med ms | warm ITL p50 med | ITL p95 med | ITL p99 med | ITL max med | >400ms items/req | SLO400 request pass | warm total med ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fused_budget128 | 2 | 6753.8 | 6754.8 | 6763.1 | 92.0 | 827.3 | 1028.2 | 1100.6 | 62/570 (10.0/req) | 0/6 | 23597.0 |
| us_budget128 | 2 | 6008.9 | 6009.9 | 6678.1 | 90.2 | 759.5 | 847.3 | 880.1 | 62/570 (10.0/req) | 0/6 | 22604.9 |
| usp_budget128 | 2 | 5980.6 | 5981.5 | 6702.6 | 91.4 | 764.4 | 839.8 | 863.0 | 62/570 (10.0/req) | 0/6 | 22751.4 |

### trace fused_budget128: 8 requests
  ttft med=6757.9 ms, prefill med=6651.9 ms, gen med=15654.5 ms, total med=23449.6 ms

### trace us_budget128: 8 requests
  ttft med=6328.9 ms, prefill med=5930.5 ms, gen med=14771.7 ms, total med=22447.1 ms

### trace usp_budget128: 8 requests
  ttft med=6356.5 ms, prefill med=5958.7 ms, gen med=14897.5 ms, total med=22600.4 ms
