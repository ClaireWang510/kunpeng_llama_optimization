# 7B G=7 numerical attribution (L=512 B=4 M=128, U_S vs U_N)

All configs: prefill token (seq0) maxabs = 0.000; differences only on decode tokens (seq1-3).

| tag | Sdec/mode | Top-1 | per-seq maxabs | maxabs | meanabs | KL mean | KL max |
|---|---|---:|---|---:|---:|---:|---:|
| sdec1 | 1 | 100% | [0, 0.494, 0.466, 0.415] | 0.494 | 0.0566 | 0.00312 | 0.00561 |
| sdec2 | 2 | 100% | [0, 0.542, 0.623, 0.415] | 0.623 | 0.0649 | 0.00390 | 0.00658 |
| default | 4 | 100% | [0, 0.472, 0.519, 0.415] | 0.519 | 0.0576 | 0.00257 | - |
| sdec10 | 10 | 75% | [0, 0.458, 0.566, 0.520] | 0.566 | 0.0629 | 0.00310 | 0.00490 |
| compat | 10 + compat | 100% | [0, 0.446, 0.498, 0.458] | 0.498 | 0.0704 | 0.00286 | 0.00449 |

The only flipped sequence at sdec10 has Native top-2 margin 0.126 (near-tie).
Conclusion: no grouping/Split-KV correctness bug; prefill exact, decode differences are FP reduction order with small KL.
