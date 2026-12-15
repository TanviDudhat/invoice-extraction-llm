# Experiment log

All scores use eval_utils on dev invoices. Unless the Data column says otherwise, the dev subset is 300 invoices (shuffle of range(1000) with random.Random(0)); E7 to E9 use all 1000 dev rows. The test set has not been used.

| ID | Change | Data | Result | Conclusion |
|----|--------|------|--------|------------|
| E0 | Zero-shot, base Qwen2.5-0.5B | 40 dev | Valid JSON 5/40; all 35 invalid outputs hit the 120-token cap | Base model does not follow the schema |
| E1 | One-shot (Template11_Instance0) | 40 dev | Valid JSON 29/40; tax correct 0/40 | One example teaches the format but not absent fields |
| E2 | Two-shot A (Template11, Template15) | 300 dev | Valid JSON 1.00; all-correct 0/300; average F1 0.761; tax precision 0.43 | Five layout-field cells stuck at 0.00: the field is absent and the model invents a value |
| E3 | Two-shot B (Template11, Template33) | 300 dev | Average F1 0.757; tax precision 0.32; copying from example 2 mostly gone | Few-shot results depend strongly on the chosen example |
| E4 | SFT, LoRA r=16, one epoch | 300 dev | Valid JSON 300/300; all-correct 251/300 (0.84); average F1 about 0.98; tax precision 1.00; 515 fields fixed, 9 regressed against E2 | Large gain; all 5 stuck cells fixed |
| E5 | Diagnosis of the layout 4 total (no training change) | 54 layout 4 rows | Total written as null in 46/54 although it is in the text; removing the title prefix fixed 0/22 | Cause unknown, documented as a limitation |
| E6 | Breakdown by flags | 300 dev | 3 of 52 wrong fields are on unsupported fields; all-correct 250/296 without unsupported rows and 187/236 without GST rows | The other 49 wrong fields are all layout 4 |
| E7 | SFT (the E4 model) on all dev rows | 1000 dev | Valid JSON 1000/1000; all-correct 824/1000 (0.82); average F1 about 0.98; tax precision 1.00; all-correct per layout 34/200 (layout 4), 197, 199, 198 and 196 of 200 for the others; rerun on the old 300 rows gave identical answers | The gain holds on the full dev set; the layout 4 total is the main failure |
| E8 | Two-shot A baseline on all dev rows | 1000 dev | Valid JSON 992/1000; all-correct 0/1000; average F1 about 0.74; tax precision 0.44; rerun on the old 300 rows changed 8 answers | The baseline is slightly run-dependent (possible cause: 16-bit arithmetic with long prompts, not verified) |
| E9 | SFT against baseline, field by field | 1000 dev | 1865 fields fixed and 41 regressed (39 layout 4 total, 1 layout 10 invoice_number, 1 layout 25 due_date); layout 4 total correct: baseline 52/200, SFT 34/200 | SFT is worse than the baseline on the layout 4 total |

## Notes

SFT settings: LoRA r=16, alpha 32, dropout 0.05 on q_proj, k_proj, v_proj and o_proj; learning rate 2e-4 with cosine schedule and 15 warmup steps; effective batch 16; max_length 576; fp16; one epoch (480 steps, 12.9 minutes on a T4). Only this one configuration has been tried, and no setting was chosen using dev results.

Dev layouts inspected so far: layout 4 (E5). No data or training change was made because of it. The average F1 in E4 is the mean of the seven rounded per-field F1 values.
