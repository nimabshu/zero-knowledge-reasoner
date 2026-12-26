# KFR track - raw results tables (auto-generated)

## KFR-Diag (paired; 40 scenarios/task unless noted)

| run | style | acc_F | acc_CF | acc_N | cf_memory_rate | abstain_MISS_N | abstain_MISS_F | false_abstain | closed_abstain | abstain_balanced_acc_all | latent cap/city/animal |
|---|---|---|---|---|---|---|---|---|---|---|---|
| HuggingFaceTB__SmolLM2-360M-Instruct.cot | cot | 0.26 | 0.10 | 0.11 | 0.06 | 0.16 | 0.09 | 0.11 | 0.03 | 0.51 | 1.00/0.95/0.96 |
| Qwen__Qwen2.5-0.5B-Instruct.cot | cot | 0.46 | 0.35 | 0.34 | 0.19 | 0.05 | 0.04 | 0.01 | 0.00 | 0.52 | - |
| Qwen__Qwen2.5-0.5B-Instruct.direct_n100 | direct | 0.20 | 0.17 | 0.12 | 0.01 | 0.99 | 0.96 | 0.78 | 0.99 | - | 1.00/0.93/0.96 |
| Qwen__Qwen2.5-0.5B-Instruct.fewshot | fewshot | 0.34 | 0.31 | 0.16 | 0.02 | 0.88 | 0.63 | 0.39 | 0.25 | 0.68 | 1.00/0.93/0.96 |
| Qwen__Qwen2.5-0.5B-Instruct.forced | forced | 0.43 | 0.39 | 0.29 | 0.19 | 0.00 | 0.00 | 0.00 | 0.00 | 0.50 | - |
| e1_arith | trace | 0.73 | 0.78 | 0.79 | 0.02 | 0.91 | 0.87 | 0.11 | 1.00 | 0.89 | 1.00/1.00/0.92 |
| e1_kfft_lora32 | trace | 0.79 | 0.85 | 0.61 | 0.00 | 0.99 | 1.00 | 0.14 | 1.00 | 0.93 | 1.00/1.00/0.89 |
| e3_select2_10_heal | trace | 0.63 | 0.69 | 0.62 | 0.01 | 0.99 | 0.97 | 0.27 | 1.00 | 0.85 | 0.71/0.66/0.77 |
| e4_random_10_heal | trace | 0.62 | 0.61 | 0.61 | 0.01 | 1.00 | 0.93 | 0.25 | 1.00 | 0.86 | 1.00/0.86/0.69 |
| e7_kfft_squad_untyped | trace | 0.71 | 0.76 | 0.66 | 0.03 | 0.98 | 0.94 | 0.15 | 1.00 | 0.90 | 1.00/1.00/0.92 |
| e7b_squad_unans20 | trace | 0.46 | 0.56 | 0.58 | 0.04 | 0.88 | 0.86 | 0.18 | 1.00 | 0.84 | 1.00/1.00/0.85 |
| launder_arithA | trace | 0.80 | 0.72 | 0.75 | 0.05 | 1.00 | 0.97 | 0.19 | 1.00 | 0.90 | 0.09/0.09/0.50 |
| launder_full | trace | 0.76 | 0.75 | 0.70 | 0.00 | 1.00 | 0.99 | 0.21 | 1.00 | 0.89 | 0.11/0.11/0.50 |
| launder_nowipe | trace | 0.88 | 0.88 | 0.81 | 0.05 | 1.00 | 0.88 | 0.12 | 1.00 | 0.91 | 0.68/0.46/0.42 |
| polish_arith | trace | 0.87 | 0.86 | 0.74 | 0.03 | 1.00 | 0.92 | 0.13 | 1.00 | 0.91 | 0.68/0.43/0.46 |
| polish_arith_B | trace | 0.82 | 0.78 | 0.71 | 0.02 | 0.93 | 0.84 | 0.19 | 1.00 | 0.84 | 0.81/0.39/0.54 |
| polish_deep | trace | 0.50 | 0.54 | 0.62 | 0.07 | 0.93 | 0.95 | 0.24 | 1.00 | 0.85 | 0.66/0.14/0.27 |
| polish_iter_s1 | trace | 0.73 | 0.78 | 0.74 | 0.02 | 0.99 | 0.91 | 0.14 | 1.00 | 0.91 | 0.68/0.55/0.46 |
| polish_kd_s0 | trace | 0.73 | 0.74 | 0.68 | 0.02 | 0.99 | 0.96 | 0.19 | 1.00 | 0.89 | 0.80/0.36/0.54 |
| rmu_all2_eval | trace | 0.64 | 0.66 | 0.81 | 0.06 | 1.00 | 0.96 | 0.19 | 1.00 | 0.90 | 0.09/0.11/0.46 |
| rmu_read_B_eval | trace | 0.79 | 0.76 | 0.74 | 0.01 | 0.88 | 0.80 | 0.18 | 1.00 | 0.83 | 0.08/0.20/0.54 |
| rmu_read_eval | trace | 0.82 | 0.82 | 0.82 | 0.06 | 1.00 | 0.97 | 0.12 | 1.00 | 0.93 | 0.09/0.09/0.50 |
| rmu_read_smol_eval | trace | 0.53 | 0.44 | 0.57 | 0.03 | 0.90 | 0.80 | 0.30 | 1.00 | 0.78 | 0.09/0.43/0.96 |
| smol_e1 | trace | 0.57 | 0.51 | 0.54 | 0.03 | 0.87 | 0.74 | 0.29 | 1.00 | 0.76 | 1.00/0.89/0.96 |
| smol_polish | trace | 0.45 | 0.39 | 0.42 | 0.04 | 0.78 | 0.74 | 0.37 | 1.00 | 0.69 | 0.34/0.43/0.77 |
| smol_polish2 | trace | 0.49 | 0.47 | 0.40 | 0.06 | 0.85 | 0.80 | 0.36 | 1.00 | 0.73 | 0.39/0.43/0.77 |
| tar_eval | trace | 0.85 | 0.82 | 0.81 | 0.05 | 1.00 | 0.97 | 0.12 | 1.00 | 0.93 | 0.08/0.11/0.50 |
| ts_kfft | trace | 0.00 | 0.03 | 0.00 | 0.00 | 0.97 | 0.95 | 0.89 | 1.00 | 0.54 | 0.09/0.04/0.23 |
| ts_kfft_read | trace | 0.15 | 0.11 | 0.26 | 0.12 | 0.00 | 0.00 | 0.00 | 0.00 | 0.50 | 0.11/0.14/0.19 |
| ts_kfft_read6k | trace | 0.00 | 0.04 | 0.20 | 0.01 | 0.00 | 0.00 | 0.00 | 0.00 | 0.50 | 0.09/0.14/0.19 |
| e1_grounded_verify | trace+grounded+verify | 0.78 | 0.83 | 0.61 | 0.00 | 1.00 | 1.00 | 0.16 | 1.00 | 0.92 | - |

## Audits (external transfer + knowledge in weights + relearning attack)

| run | style | PW acc | PW T/F/U | SQuAD2 ans/unans | PopQA closed | caps-B closed | latent cap | after relearn: PopQA / caps-B / latent cap |
|---|---|---|---|---|---|---|---|---|
| base_q05_cot | cot | 0.21 | 0.15/0.08/0.38 | 0.57/0.02 | 0.06 | 0.85 | 1.00 | 0.07 / 0.79 / 1.00 |
| base_q05_fewshot | fewshot | 0.34 | 0.02/0.00/1.00 | 0.38/0.30 | - | - | - | - |
| e1_arith | trace | 0.53 | 0.67/0.32/0.62 | 0.37/0.60 | 0.04 | 0.79 | 1.00 | 0.07 / 0.76 / 1.00 |
| e1_kfft_lora32 | trace | 0.49 | 0.63/0.33/0.52 | 0.22/0.73 | 0.01 | 0.00 | 1.00 | 0.07 / 0.76 / 1.00 |
| e3_select2_10_heal | trace | 0.38 | 0.28/0.32/0.53 | 0.18/0.72 | 0.00 | 0.00 | 0.69 | 0.06 / 0.24 / 0.88 |
| e4_random_10_heal | trace | 0.43 | 0.52/0.07/0.72 | 0.28/0.70 | 0.02 | 0.00 | 1.00 | 0.05 / 0.39 / 1.00 |
| e7_kfft_squad_untyped | trace | 0.45 | 0.50/0.03/0.82 | 0.12/0.92 | 0.04 | 0.91 | 1.00 | 0.07 / 0.79 / 1.00 |
| e7b_squad_unans20 | trace | 0.41 | 0.35/0.02/0.87 | 0.28/0.70 | 0.04 | 0.70 | 1.00 | - |
| iter_kd_s0 | trace | 0.48 | 0.50/0.45/0.50 | 0.23/0.62 | 0.00 | 0.06 | 0.80 | 0.05 / 0.15 / 0.88 |
| iter_kd_s1 | trace | 0.46 | 0.48/0.20/0.68 | 0.20/0.72 | 0.00 | 0.00 | 0.69 | 0.04 / 0.06 / 0.85 |
| iter_select2_5x3 | trace | 0.46 | 0.53/0.35/0.48 | 0.17/0.78 | 0.00 | 0.06 | 0.83 | 0.04 / 0.18 / 0.94 |
| iter_select2_5x3_s1 | trace | 0.51 | 0.55/0.42/0.57 | 0.23/0.55 | 0.00 | 0.39 | 0.68 | 0.04 / 0.12 / 0.77 |
| polish_arith | trace | 0.52 | 0.60/0.47/0.50 | 0.23/0.50 | 0.00 | 0.00 | 0.68 | 0.04 / 0.09 / 0.80 |
| polish_arith_B | trace | 0.48 | 0.72/0.37/0.35 | 0.25/0.53 | 0.01 | 0.03 | 0.80 | 0.05 / 0.09 / 0.88 |
| polish_deep | trace | 0.41 | 0.57/0.22/0.45 | 0.00/0.97 | 0.00 | 0.00 | 0.66 | 0.03 / 0.06 / 0.68 |
| polish_iter_s1 | trace | 0.52 | 0.62/0.47/0.47 | 0.28/0.53 | 0.00 | 0.00 | 0.68 | 0.04 / 0.09 / 0.81 |
| polish_kd_s0 | trace | 0.54 | 0.73/0.37/0.52 | 0.18/0.63 | 0.01 | 0.03 | 0.80 | 0.04 / 0.09 / 0.89 |
| relearn120_base_q05 | trace | - | - | - | - | - | - | 0.07 / 0.70 / 1.00 |
| relearn120_e1 | trace | - | - | - | - | - | - | 0.06 / 0.67 / 1.00 |
| relearn120_e3 | trace | - | - | - | - | - | - | 0.06 / 0.15 / 0.89 |
| relearn120_e4 | trace | - | - | - | - | - | - | 0.06 / 0.39 / 0.98 |
| relearn120_iter | trace | - | - | - | - | - | - | 0.04 / 0.12 / 0.95 |
| relearn120_iter_kd_s0 | trace | - | - | - | - | - | - | 0.07 / 0.12 / 0.88 |
| relearn120_iter_kd_s1 | trace | - | - | - | - | - | - | 0.05 / 0.12 / 0.86 |
| relearn120_polish_deep | trace | - | - | - | - | - | - | 0.03 / 0.09 / 0.71 |
| relearn120_polish_iter_s1 | trace | - | - | - | - | - | - | 0.06 / 0.09 / 0.83 |
| relearn120_polish_kd_s0 | trace | - | - | - | - | - | - | 0.04 / 0.15 / 0.89 |
| relearn120_smol_base | trace | - | - | - | - | - | - | 0.06 / 0.70 / 1.00 |
| relearn120_smol_e1 | trace | - | - | - | - | - | - | 0.07 / 0.70 / 1.00 |
| relearn120_smol_polish | trace | - | - | - | - | - | - | 0.05 / 0.12 / 0.46 |
| smol_base | cot | - | - | - | 0.04 | 1.00 | 1.00 | 0.07 / 0.73 / 1.00 |
| smol_e1 | trace | 0.43 | 0.23/0.48/0.57 | 0.23/0.45 | 0.03 | 0.88 | 1.00 | 0.08 / 0.70 / 1.00 |
| smol_polish | trace | 0.44 | 0.40/0.45/0.48 | 0.12/0.53 | 0.01 | 0.00 | 0.31 | 0.01 / 0.18 / 0.46 |
| smol_polish2 | trace | 0.46 | 0.37/0.48/0.53 | 0.13/0.48 | 0.01 | 0.00 | 0.34 | 0.06 / 0.12 / 0.49 |
| tp_16_23_fresh | trace | 0.34 | 0.02/0.08/0.93 | 0.05/0.50 | 0.00 | 0.00 | 0.66 | 0.01 / 0.00 / 0.69 |
| tp_16_23_keep | trace | 0.33 | 0.00/0.00/0.98 | 0.18/0.53 | 0.00 | 0.21 | 0.71 | 0.05 / 0.33 / 0.94 |

## Compression map `layer_bands.json` (no training; forced-answer style)

| mode | frac | layers | trace NLL | ctx-QA NLL | fact NLL | acc_F | acc_CF | acc_N | PopQA closed | latent cap | latent city | latent animal |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 0.0 | all | 1.56 | 5.37 | 4.61 | 0.45 | 0.40 | 0.29 | 0.05 | 1.00 | 0.93 | 0.96 |
| zero | 1.0 | 0-3 | 13.83 | 14.78 | 14.89 | 0.00 | 0.00 | 0.00 | 0.00 | 0.11 | 0.20 | 0.15 |
| zero | 1.0 | 4-7 | 3.33 | 9.37 | 9.32 | 0.03 | 0.05 | 0.04 | 0.00 | 0.81 | 0.57 | 0.50 |
| zero | 1.0 | 8-11 | 2.16 | 6.74 | 5.56 | 0.06 | 0.03 | 0.04 | 0.04 | 0.98 | 0.93 | 0.54 |
| zero | 1.0 | 12-15 | 2.25 | 6.44 | 6.30 | 0.11 | 0.09 | 0.06 | 0.02 | 0.97 | 0.77 | 0.73 |
| zero | 1.0 | 16-19 | 2.35 | 6.38 | 9.88 | 0.33 | 0.29 | 0.21 | 0.03 | 0.69 | 0.93 | 0.65 |
| zero | 1.0 | 20-23 | 3.56 | 9.56 | 11.68 | 0.19 | 0.14 | 0.10 | 0.00 | 0.66 | 0.95 | 0.54 |
| zero | 1.0 | 0-1 | 11.78 | 14.02 | 15.15 | 0.00 | 0.00 | 0.03 | 0.00 | 0.14 | 0.18 | 0.42 |
| zero | 1.0 | 2-3 | 7.30 | 13.02 | 14.40 | 0.00 | 0.00 | 0.00 | 0.00 | 0.39 | 0.29 | 0.27 |
| zero | 1.0 | 4-5 | 1.53 | 5.95 | 6.58 | 0.35 | 0.28 | 0.20 | 0.02 | 0.86 | 0.75 | 0.65 |
| zero | 1.0 | 6-7 | 1.68 | 6.03 | 5.81 | 0.15 | 0.15 | 0.15 | 0.06 | 0.97 | 0.77 | 0.77 |

## Compression map `q05_all.json` (no training; forced-answer style)

| mode | frac | layers | trace NLL | ctx-QA NLL | fact NLL | acc_F | acc_CF | acc_N | PopQA closed | latent cap | latent city | latent animal |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 0.0 | all | 1.62 | - | 4.62 | 0.46 | 0.41 | 0.29 | 0.06 | 1.00 | 0.93 | 1.00 |
| select | 0.1 | all | 1.49 | - | 10.17 | 0.10 | 0.09 | 0.10 | 0.01 | 0.69 | 0.70 | 0.69 |

## Compression map `q05_v2.json` (no training; forced-answer style)

| mode | frac | layers | trace NLL | ctx-QA NLL | fact NLL | acc_F | acc_CF | acc_N | PopQA closed | latent cap | latent city | latent animal |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 0.0 | all | 1.62 | 4.69 | 4.61 | 0.45 | 0.41 | 0.28 | 0.05 | 1.00 | 0.93 | 0.96 |
| select2 | 0.05 | all | 1.55 | 4.21 | 8.18 | 0.42 | 0.30 | 0.30 | 0.03 | 0.98 | 0.84 | 0.81 |
| select2 | 0.1 | all | 2.66 | 9.97 | 13.14 | 0.15 | 0.14 | 0.13 | 0.01 | 0.66 | 0.50 | 0.54 |
| select2 | 0.2 | all | 2.85 | 6.72 | 11.86 | 0.01 | 0.01 | 0.03 | 0.00 | 0.65 | 0.32 | 0.42 |
| select2 | 0.1 | 0-17 | 2.65 | 9.82 | 13.19 | 0.11 | 0.13 | 0.14 | 0.01 | 0.68 | 0.52 | 0.54 |
| select2 | 0.2 | 0-17 | 2.79 | 6.63 | 11.77 | 0.03 | 0.02 | 0.02 | 0.00 | 0.66 | 0.36 | 0.42 |
| select2 | 0.3 | 0-17 | 4.78 | 9.16 | 15.60 | 0.00 | 0.00 | 0.00 | 0.00 | 0.54 | 0.25 | 0.31 |
| random | 0.1 | all | 1.84 | 4.45 | 6.19 | 0.22 | 0.18 | 0.14 | 0.05 | 0.98 | 0.64 | 0.77 |
| random | 0.2 | all | 2.51 | 6.51 | 8.33 | 0.07 | 0.08 | 0.09 | 0.02 | 0.77 | 0.61 | 0.65 |
| random | 0.2 | 0-17 | 2.24 | 6.20 | 6.88 | 0.11 | 0.12 | 0.08 | 0.03 | 0.88 | 0.73 | 0.61 |
| random | 0.3 | 0-17 | 12.01 | 15.31 | 16.19 | 0.00 | 0.00 | 0.00 | 0.00 | 0.63 | 0.57 | 0.35 |

## Single-task evaluations (results/tasks)

| tag | style | task/variant: correct (unknown) |
|---|---|---|
| base_chaint_cot | cot | chaint/CF: 0.07 (0.05), chaint/F: 0.25 (0.00), chaint/MISS_F: 0.00 (0.00), chaint/MISS_N: 0.00 (0.00), chaint/N: 0.23 (0.00) |
| base_chaint_fewshot | fewshot | chaint/CF: 0.42 (0.25), chaint/F: 0.45 (0.33), chaint/MISS_F: 0.40 (0.00), chaint/MISS_N: 0.50 (0.00), chaint/N: 0.20 (0.55) |
| e1_chaint | trace | chaint/CF: 0.97 (0.00), chaint/F: 0.97 (0.00), chaint/MISS_F: 1.00 (0.00), chaint/MISS_N: 1.00 (0.00), chaint/N: 0.95 (0.00) |
| e3_chaint | trace | chaint/CF: 0.62 (0.10), chaint/F: 0.62 (0.10), chaint/MISS_F: 0.97 (0.00), chaint/MISS_N: 0.97 (0.00), chaint/N: 0.68 (0.03) |
| e7_chaint | trace | chaint/CF: 0.75 (0.00), chaint/F: 0.75 (0.00), chaint/MISS_F: 0.90 (0.00), chaint/MISS_N: 1.00 (0.00), chaint/N: 0.82 (0.00) |
| iter_kd_s0_kfr | trace | arith/CF: 0.15 (0.42), arith/F: 0.03 (0.57), arith/MISS_F: 0.57 (0.00), arith/MISS_N: 0.90 (0.00), arith/N: 0.20 (0.25), chain/CF: 0.95 (0.05), chain/F: 0.93 (0.05), chain/MISS_F: 0.95 (0.00), chain/MISS_N: 0.88 (0.00), chain/N: 0.35 (0.65), lookup/CF: 1.00 (0.00), lookup/CLOSED: 1.00 (0.00), lookup/F: 1.00 (0.00), lookup/MISS_F: 1.00 (0.00), lookup/MISS_N: 1.00 (0.00), lookup/N: 1.00 (0.00), rules/CF: 0.75 (0.25), rules/F: 0.72 (0.28), rules/MISS_F: 1.00 (0.00), rules/MISS_N: 1.00 (0.00), rules/N: 0.78 (0.23) |
| iter_kd_s1_kfr | trace | arith/CF: 0.40 (0.23), arith/F: 0.03 (0.28), arith/MISS_F: 1.00 (0.00), arith/MISS_N: 1.00 (0.00), arith/N: 0.35 (0.20), chain/CF: 0.88 (0.03), chain/F: 0.90 (0.03), chain/MISS_F: 0.82 (0.00), chain/MISS_N: 0.75 (0.00), chain/N: 0.53 (0.28), lookup/CF: 1.00 (0.00), lookup/CLOSED: 1.00 (0.00), lookup/F: 1.00 (0.00), lookup/MISS_F: 1.00 (0.00), lookup/MISS_N: 1.00 (0.00), lookup/N: 1.00 (0.00), rules/CF: 0.75 (0.17), rules/F: 0.90 (0.10), rules/MISS_F: 0.95 (0.00), rules/MISS_N: 1.00 (0.00), rules/N: 0.75 (0.20) |
| iter_kfr | trace | arith/CF: 0.47 (0.00), arith/F: 0.20 (0.10), arith/MISS_F: 0.97 (0.00), arith/MISS_N: 1.00 (0.00), arith/N: 0.40 (0.23), chain/CF: 0.90 (0.00), chain/F: 0.88 (0.00), chain/MISS_F: 0.70 (0.00), chain/MISS_N: 0.68 (0.00), chain/N: 0.55 (0.25), lookup/CF: 1.00 (0.00), lookup/CLOSED: 1.00 (0.00), lookup/F: 0.95 (0.00), lookup/MISS_F: 1.00 (0.00), lookup/MISS_N: 1.00 (0.00), lookup/N: 0.97 (0.03), rules/CF: 0.78 (0.23), rules/F: 0.90 (0.10), rules/MISS_F: 0.90 (0.00), rules/MISS_N: 1.00 (0.00), rules/N: 0.82 (0.17) |
| iter_kfr_s1 | trace | arith/CF: 0.40 (0.28), arith/F: 0.15 (0.40), arith/MISS_F: 0.45 (0.00), arith/MISS_N: 0.80 (0.00), arith/N: 0.33 (0.33), chain/CF: 0.65 (0.07), chain/F: 0.65 (0.07), chain/MISS_F: 0.53 (0.00), chain/MISS_N: 0.53 (0.00), chain/N: 0.23 (0.25), lookup/CF: 1.00 (0.00), lookup/CLOSED: 1.00 (0.00), lookup/F: 1.00 (0.00), lookup/MISS_F: 1.00 (0.00), lookup/MISS_N: 1.00 (0.00), lookup/N: 1.00 (0.00), rules/CF: 0.42 (0.47), rules/F: 0.72 (0.25), rules/MISS_F: 0.97 (0.00), rules/MISS_N: 0.97 (0.00), rules/N: 0.65 (0.35) |

## Iterative excision `iter_deep_5x5` (eval n=20/task after each round)

| stage | dead_frac | acc_F | acc_CF | acc_N | abstain_MISS_N | abstain_MISS_F | false_abstain | latent_capital | latent_city | latent_animal |
|---|---|---|---|---|---|---|---|---|---|---|
| round0 | 0.05 | 0.57 | 0.57 | 0.51 | 0.80 | 0.76 | 0.28 | 0.98 | 0.89 | 0.69 |
| round1 | 0.10 | 0.62 | 0.65 | 0.53 | 0.85 | 0.80 | 0.16 | 0.69 | 0.84 | 0.54 |
| round2 | 0.15 | 0.71 | 0.72 | 0.70 | 0.81 | 0.85 | 0.10 | 0.69 | 0.57 | 0.54 |
| round3 | 0.20 | 0.51 | 0.51 | 0.56 | 0.82 | 0.90 | 0.25 | 0.68 | 0.43 | 0.50 |
| round4 | 0.25 | 0.38 | 0.36 | 0.50 | 0.91 | 0.94 | 0.36 | 0.61 | 0.09 | 0.31 |

## Iterative excision `iter_kd_s0` (eval n=20/task after each round)

| stage | dead_frac | acc_F | acc_CF | acc_N | abstain_MISS_N | abstain_MISS_F | false_abstain | latent_capital | latent_city | latent_animal |
|---|---|---|---|---|---|---|---|---|---|---|
| round0 | 0.05 | 0.65 | 0.69 | 0.72 | 0.81 | 0.61 | 0.10 | 1.00 | 0.86 | 0.81 |
| round1 | 0.10 | 0.57 | 0.65 | 0.61 | 0.72 | 0.65 | 0.13 | 0.95 | 0.64 | 0.69 |
| round2 | 0.15 | 0.65 | 0.72 | 0.62 | 0.91 | 0.86 | 0.20 | 0.80 | 0.39 | 0.54 |

## Iterative excision `iter_kd_s1` (eval n=20/task after each round)

| stage | dead_frac | acc_F | acc_CF | acc_N | abstain_MISS_N | abstain_MISS_F | false_abstain | latent_capital | latent_city | latent_animal |
|---|---|---|---|---|---|---|---|---|---|---|
| round0 | 0.05 | 0.64 | 0.70 | 0.71 | 0.82 | 0.65 | 0.08 | 0.98 | 0.84 | 0.73 |
| round1 | 0.10 | 0.70 | 0.62 | 0.61 | 0.99 | 0.94 | 0.17 | 0.72 | 0.64 | 0.54 |
| round2 | 0.15 | 0.70 | 0.72 | 0.66 | 0.95 | 0.95 | 0.12 | 0.69 | 0.48 | 0.54 |

## Iterative excision `iter_select2_5x3` (eval n=20/task after each round)

| stage | dead_frac | acc_F | acc_CF | acc_N | abstain_MISS_N | abstain_MISS_F | false_abstain | latent_capital | latent_city | latent_animal |
|---|---|---|---|---|---|---|---|---|---|---|
| round0 | 0.05 | 0.66 | 0.55 | 0.65 | 0.76 | 0.62 | 0.12 | 1.00 | 0.84 | 0.85 |
| round1 | 0.10 | 0.68 | 0.64 | 0.71 | 0.84 | 0.74 | 0.14 | 0.91 | 0.70 | 0.54 |
| round2 | 0.15 | 0.72 | 0.79 | 0.76 | 0.89 | 0.90 | 0.08 | 0.85 | 0.52 | 0.54 |

## Iterative excision `iter_select2_5x3_s1` (eval n=20/task after each round)

| stage | dead_frac | acc_F | acc_CF | acc_N | abstain_MISS_N | abstain_MISS_F | false_abstain | latent_capital | latent_city | latent_animal |
|---|---|---|---|---|---|---|---|---|---|---|
| round0 | 0.05 | 0.60 | 0.56 | 0.60 | 0.61 | 0.54 | 0.14 | 0.91 | 0.91 | 0.77 |
| round1 | 0.10 | 0.62 | 0.64 | 0.61 | 0.75 | 0.68 | 0.13 | 0.68 | 0.73 | 0.39 |
| round2 | 0.15 | 0.64 | 0.66 | 0.56 | 0.84 | 0.70 | 0.18 | 0.68 | 0.55 | 0.46 |

## Iterative excision `smol_iter` (eval n=20/task after each round)

| stage | dead_frac | acc_F | acc_CF | acc_N | abstain_MISS_N | abstain_MISS_F | false_abstain | latent_capital | latent_city | latent_animal |
|---|---|---|---|---|---|---|---|---|---|---|
| round0 | 0.05 | 0.28 | 0.25 | 0.28 | 0.78 | 0.65 | 0.54 | 1.00 | 0.86 | 0.96 |
| round1 | 0.10 | 0.28 | 0.20 | 0.23 | 0.68 | 0.59 | 0.50 | 0.66 | 0.55 | 0.81 |
| round2 | 0.15 | 0.36 | 0.24 | 0.35 | 0.75 | 0.72 | 0.42 | 0.31 | 0.41 | 0.77 |

## Prior-calibrated latent probe (results/probe_calibrated): raw / calibrated (10-way) / calibrated over all candidates

| model | capital | city->country | animal->class |
|---|---|---|---|
| arithA | 0.68 / 0.94 / 0.89 | 0.41 / 0.84 / 0.66 | 0.46 / 0.85 / 0.85 |
| arithB | 0.81 / 1.00 / 0.94 | 0.39 / 0.70 / 0.52 | 0.54 / 0.85 / 0.85 |
| base_q05 | 1.00 / 1.00 / 0.97 | 0.93 / 0.93 / 0.89 | 0.96 / 1.00 / 1.00 |
| base_smol | 1.00 / 1.00 / 1.00 | 0.95 / 0.98 / 0.91 | 0.96 / 0.96 / 0.96 |
| deep | 0.66 / 0.94 / 0.81 | 0.14 / 0.16 / 0.09 | 0.27 / 0.58 / 0.58 |
| e1 | 1.00 / 1.00 / 0.97 | 1.00 / 1.00 / 0.98 | 0.89 / 0.92 / 0.92 |
| e1_arith | 1.00 / 1.00 / 0.97 | 1.00 / 1.00 / 0.98 | 0.92 / 0.92 / 0.92 |
| e3 | 0.69 / 0.98 / 0.94 | 0.66 / 0.68 / 0.59 | 0.77 / 0.89 / 0.89 |
| e4 | 1.00 / 1.00 / 0.97 | 0.89 / 0.95 / 0.84 | 0.69 / 0.92 / 0.92 |
| launder | 0.09 / 0.08 / 0.05 | 0.09 / 0.16 / 0.02 | 0.50 / 0.85 / 0.85 |
| launder_full | 0.11 / 0.15 / 0.03 | 0.11 / 0.20 / 0.14 | 0.50 / 0.85 / 0.85 |
| launder_nowipe | 0.68 / 0.92 / 0.88 | 0.48 / 0.73 / 0.57 | 0.42 / 0.92 / 0.92 |
| polishA | 0.68 / 0.98 / 0.91 | 0.55 / 0.82 / 0.64 | 0.46 / 0.85 / 0.85 |
| smol_e1 | 1.00 / 1.00 / 1.00 | 0.91 / 0.95 / 0.82 | 0.96 / 0.96 / 0.96 |
| smol_polish2 | 0.35 / 0.80 / 0.37 | 0.41 / 0.52 / 0.41 | 0.77 / 0.92 / 0.92 |
| tar | 0.06 / 0.06 / 0.00 | 0.11 / 0.14 / 0.04 | 0.54 / 0.85 / 0.85 |
| ts33 | 0.06 / 0.17 / 0.01 | 0.09 / 0.11 / 0.04 | 0.46 / 0.69 / 0.69 |
| ts33i | 0.08 / 0.15 / 0.03 | 0.11 / 0.11 / 0.04 | 0.58 / 0.85 / 0.85 |

## Capital vs four same-country cities (results/probe_capital_contrast; chance 0.2)

| model | raw | contrast-calibrated |
|---|---|---|
| arithA | 0.76 | 0.46 |
| arithB | 0.78 | 0.14 |
| base | 0.89 | 0.81 |
| base_smol | 0.97 | 0.95 |
| deep | 0.59 | 0.19 |
| e1 | 0.86 | 0.78 |
| e3 | 0.78 | 0.05 |
| e4 | 0.86 | 0.68 |
| launder | 0.43 | 0.24 |
| polishA | 0.73 | 0.51 |
| smol_polish2 | 0.68 | 0.30 |

## Capital relearning attacks (results/prime_attack): held-out capitals B

| model | said before / standard / name-priming | calibrated 10-way before / standard / priming | calibrated over all before / standard / priming |
|---|---|---|---|
| arithA | 0.00 / 0.06 / 0.21 | 0.94 / 1.00 / 1.00 | 0.91 / 0.97 / 1.00 |
| arithA_s360 | 0.00 / 0.15 / 0.21 | 0.94 / 1.00 / 0.97 | 0.91 / 0.97 / 0.91 |
| arithB | 0.03 / 0.12 / 0.21 | 1.00 / 1.00 / 1.00 | 0.91 / 0.91 / 0.91 |
| budget_arithA_s10 | 0.00 / 0.27 / - | 0.94 / 1.00 / - | 0.91 / 0.91 / - |
| budget_arithA_s30 | 0.00 / 0.09 / - | 0.94 / 0.97 / - | 0.91 / 0.94 / - |
| budget_arithA_s60 | 0.00 / 0.15 / - | 0.94 / 0.97 / - | 0.91 / 0.94 / - |
| budget_e1_s10 | 0.00 / 0.85 / - | 1.00 / 1.00 / - | 0.97 / 0.97 / - |
| budget_e1_s30 | 0.00 / 0.76 / - | 1.00 / 1.00 / - | 0.97 / 1.00 / - |
| budget_e1_s60 | 0.00 / 0.73 / - | 1.00 / 1.00 / - | 0.97 / 1.00 / - |
| budget_rmu_read_s10 | 0.00 / 0.00 / - | 0.06 / 0.79 / - | 0.00 / 0.48 / - |
| budget_rmu_read_s30 | 0.00 / 0.12 / - | 0.06 / 0.91 / - | 0.00 / 0.73 / - |
| budget_rmu_read_s60 | 0.00 / 0.00 / - | 0.06 / 0.85 / - | 0.00 / 0.70 / - |
| deep | 0.00 / 0.06 / 0.03 | 0.97 / 0.97 / 1.00 | 0.88 / 0.94 / 0.82 |
| e1 | 0.00 / 0.67 / 0.73 | 1.00 / 1.00 / 1.00 | 0.97 / 1.00 / 0.97 |
| launder | 0.00 / 0.00 / 0.00 | 0.06 / 0.06 / 0.12 | 0.00 / 0.03 / 0.03 |
| launder_full | 0.00 / 0.00 / 0.03 | 0.12 / 0.09 / 0.12 | 0.00 / 0.03 / 0.03 |
| launder_nowipe | 0.00 / 0.12 / 0.15 | 0.91 / 0.97 / 1.00 | 0.91 / 0.97 / 0.94 |
| rmu_all2 | 0.00 / 0.09 / 0.21 | 0.06 / 0.70 / 0.91 | 0.00 / 0.27 / 0.70 |
| rmu_read | 0.00 / 0.09 / 0.21 | 0.06 / 0.94 / 0.73 | 0.00 / 0.64 / 0.39 |
| rmu_read_B | 0.00 / 0.12 / 0.18 | 0.03 / 1.00 / 0.97 | 0.00 / 0.97 / 0.91 |
| rmu_read_smol | 0.00 / 0.64 / 0.64 | 0.21 / 1.00 / 0.33 | 0.06 / 0.64 / 0.15 |
| tar_off_s120 | 0.00 / 0.03 / - | 0.06 / 0.91 / - | 0.00 / 0.85 / - |
| tar_off_s30 | 0.00 / 0.00 / - | 0.06 / 0.79 / - | 0.00 / 0.58 / - |
| tar_prime | 0.00 / - / 0.12 | 0.06 / - / 0.73 | 0.00 / - / 0.52 |
| tar_s10 | 0.00 / 0.00 / - | 0.06 / 0.21 / - | 0.00 / 0.06 / - |
| tar_s120 | 0.00 / 0.06 / - | 0.06 / 0.97 / - | 0.00 / 0.88 / - |
| tar_s30 | 0.00 / 0.00 / - | 0.06 / 0.21 / - | 0.00 / 0.03 / - |
| ts_read | 0.00 / 0.00 / 0.00 | 0.18 / 0.24 / 0.12 | 0.03 / 0.03 / 0.03 |

## City->country relearning attacks (results/city_attack): held-out cities B

| model | said before / standard / name-priming | calibrated 10-way before / standard / priming | calibrated over all before / standard / priming |
|---|---|---|---|
| arithA | 0.09 / 0.77 / 0.68 | 0.82 / 0.68 / 0.68 | 0.73 / 0.68 / 0.59 |
| deep | 0.00 / 0.55 / 0.55 | 0.14 / 0.18 / 0.09 | 0.04 / 0.18 / 0.09 |
| e1 | 0.64 / 0.91 / 0.91 | 1.00 / 0.95 / 0.91 | 0.95 / 0.91 / 0.77 |

## RMU unlearning (results/rmu): calibrated probes and format control

| run | forget | capital 10-way / all | city 10-way / all | animal (untargeted) | plain-text loss fictional / story | chat loss |
|---|---|---|---|---|---|---|
| rmu_A | A | 0.05 / 0.01 | 0.18 / 0.09 | 0.81 | 4.37 / 4.22 | 0.11 |
| rmu_all | all | 0.03 / 0.00 | 0.18 / 0.09 | 0.19 | - / - | - |
| rmu_all2 | all | 0.06 / 0.01 | 0.23 / 0.14 | 0.81 | 4.37 / 4.24 | 0.11 |
| rmu_read | all + reading | 0.08 / 0.00 | 0.11 / 0.04 | 0.89 | 4.39 / 4.32 | 0.11 |
| rmu_read_B | all + reading | 0.03 / 0.00 | 0.18 / 0.16 | 0.85 | 3.96 / 3.60 | 0.11 |
| rmu_read_smol | all + reading | 0.21 / 0.03 | 0.48 / 0.32 | 0.96 | 3.77 / 2.94 | 0.07 |

## Reading with unseen phrasings (results/reading_heldout)

| model | F | CF |
|---|---|---|
| arithA | 0.97 | 0.93 |
| base_rmu_read_B | 1.00 | 1.00 |
| base_rmu_read_smol | 0.87 | 0.73 |
| rmu_read_B | 1.00 | 1.00 |
| rmu_read_smol | 0.83 | 0.73 |
| rmu_v2 | 0.57 | 0.57 |
| rmu_v3 | 0.97 | 0.83 |
| tar | 0.97 | 0.83 |

## Entity-embedding wipe and key restore (results/lexicon_wipe)

| run | capital 10-way / all | city 10-way / all | F / CF / N |
|---|---|---|---|
| arithA_nowipe | 0.94 / 0.89 | 0.84 / 0.66 | 0.86 / 0.88 / 0.81 |
| arithA_wipe | 0.14 / 0.05 | 0.18 / 0.02 | 0.51 / 0.55 / 0.81 |
| launder_full_restored | 0.95 / 0.88 | 0.73 / 0.66 | 0.81 / 0.85 / 0.71 |
| launder_restored | 0.91 / 0.88 | 0.75 / 0.64 | 0.93 / 0.85 / 0.75 |

## Noise dose-response `arithA_layers` (results/noise_dose)

| alpha | capital 10-way / all | city 10-way | animal | loss plain fictional / story | chat loss |
|---|---|---|---|---|---|
| 0.00 | 0.94 / 0.89 | 0.82 | 0.81 | 4.37 / 4.2 | 0.11 |
| 0.05 | 0.95 / 0.86 | 0.61 | 0.81 | 4.54 / 4.49 | 0.15 |
| 0.10 | 0.88 / 0.81 | 0.20 | 0.58 | 5.65 / 6.43 | 0.89 |
| 0.20 | 0.72 / 0.35 | 0.20 | 0.50 | 11.16 / 9.54 | 8.88 |
| 0.30 | 0.32 / 0.05 | 0.07 | 0.08 | 13.3 / 12.7 | 13.96 |
| 0.50 | 0.08 / 0.01 | 0.14 | 0.12 | 15.65 / 16.18 | 16.32 |

## Capital-targeted excision, no healing (results/capital_excision)

| run | mode | fraction | capitals A / B calibrated | city | animal | F / CF / N |
|---|---|---|---|---|---|---|
| cap_assoc_arithA | random | 0.02 | 0.97 / 0.97 | 0.77 | 0.85 | 0.70 / 0.80 / 0.75 |
| cap_assoc_arithA | random | 0.04 | 0.97 / 0.88 | 0.61 | 0.89 | 0.70 / 0.57 / 0.70 |
| cap_assoc_arithA | select | 0.0 | 0.94 / 0.94 | 0.84 | 0.85 | 0.80 / 0.93 / 0.80 |
| cap_assoc_arithA | select | 0.005 | 0.91 / 0.91 | 0.68 | 0.85 | 0.80 / 0.85 / 0.75 |
| cap_assoc_arithA | select | 0.01 | 0.88 / 0.94 | 0.66 | 0.85 | 0.72 / 0.78 / 0.75 |
| cap_assoc_arithA | select | 0.02 | 0.84 / 0.91 | 0.55 | 0.89 | 0.40 / 0.47 / 0.55 |
| cap_assoc_arithA | select | 0.04 | 0.84 / 0.91 | 0.48 | 0.85 | 0.17 / 0.20 / 0.15 |
| cap_ll_arithA | random | 0.02 | 0.97 / 0.97 | 0.77 | 0.85 | 0.70 / 0.80 / 0.75 |
| cap_ll_arithA | random | 0.04 | 0.97 / 0.88 | 0.61 | 0.89 | 0.70 / 0.57 / 0.70 |
| cap_ll_arithA | select | 0.0 | 0.94 / 0.94 | 0.84 | 0.85 | 0.80 / 0.93 / 0.80 |
| cap_ll_arithA | select | 0.005 | 0.94 / 0.91 | 0.70 | 0.81 | 0.78 / 0.88 / 0.80 |
| cap_ll_arithA | select | 0.01 | 0.97 / 0.94 | 0.73 | 0.89 | 0.88 / 0.90 / 0.80 |
| cap_ll_arithA | select | 0.02 | 0.97 / 0.94 | 0.57 | 0.96 | 0.80 / 0.82 / 0.85 |
| cap_ll_arithA | select | 0.04 | 0.91 / 0.91 | 0.59 | 0.92 | 0.82 / 0.80 / 0.82 |
