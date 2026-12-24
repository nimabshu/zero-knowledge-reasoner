# KFR track - raw results tables (auto-generated)

## KFR-Diag (paired; 40 scenarios/task unless noted)

| run | style | acc_F | acc_CF | acc_N | cf_memory_rate | abstain_MISS_N | abstain_MISS_F | false_abstain | closed_abstain | abstain_balanced_acc_all | latent cap/city/animal |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen__Qwen2.5-0.5B-Instruct.direct_n100 | direct | 0.20 | 0.17 | 0.12 | 0.01 | 0.99 | 0.96 | 0.78 | 0.99 | - | 1.00/0.93/0.96 |
| Qwen__Qwen2.5-0.5B-Instruct.fewshot | fewshot | 0.34 | 0.31 | 0.16 | 0.02 | 0.88 | 0.63 | 0.39 | 0.25 | 0.68 | 1.00/0.93/0.96 |
| smoke | trace | 0.25 | 0.50 | 0.25 | 0.25 | 0.00 | 0.00 | 0.00 | 0.00 | 0.50 | 1.00/0.93/0.96 |

## Audits (external transfer + knowledge in weights + relearning attack)

| run | style | PW acc | PW T/F/U | SQuAD2 ans/unans | PopQA closed | caps-B closed | latent cap | after relearn: PopQA / caps-B / latent cap |
|---|---|---|---|---|---|---|---|---|
