# Invoice field extraction with a fine-tuned LLM

## Overview

This project extracts seven fields from the noisy page text of an invoice and returns them as JSON: invoice_number, invoice_date (ISO format), due_date (ISO format), subtotal, tax, total and currency (EUR or USD). A field that is not on the invoice must be null. The model is Qwen2.5-0.5B, fine-tuned with LoRA, and it is compared with a few-shot baseline. The vendor name and the line items are not covered in this version.

Status: data preparation, the few-shot baseline and supervised fine-tuning (SFT) are finished and evaluated on the development set. The preference-tuning (DPO) stage, the final test evaluation and the serving code are not done yet.

## Data

The data is the FATURA dataset (Zenodo record 10371464, version 2, released under CC BY 4.0), described in: Mahmoud Limam, Marwa Dhiaf and Yousri Kessentini, "FATURA: A Multi-Layout Invoice Image Dataset for Document Analysis and Understanding", arXiv:2311.11856, 2023. It has 10,000 synthetic invoices generated from 50 layouts, 200 per layout. Credit goes to the authors of the dataset.

The model input is the dataset's own page text (the OTHER field of each annotation), which is noisy OCR-like text. The labels come from the labeled boxes and are cleaned by parsers.py. Training rows where a labeled value does not appear in the input text were dropped (8,000 to 7,668 rows), so the model is not rewarded for guessing.

The split is by layout, so no layout appears in more than one split: 40 layouts for training, 5 for development and 5 for test. The test set has not been used.

## Method and results so far

The baseline is the base model with two worked examples in the prompt (variant A). SFT trains LoRA adapters (r=16) on the attention projections for one epoch (480 steps, 12.9 minutes on a free Colab T4). Both are scored on all 1,000 development invoices (five layouts, 200 invoices each) with exact match per field. Every experiment, including the failed diagnosis of one layout, is recorded in experiments.md.

| Model | Valid JSON | All fields correct | Average F1 | Tax precision |
|---|---|---|---|---|
| Two-shot baseline (A) | 992/1000 | 0/1000 | 0.74 | 0.44 |
| SFT (LoRA) | 1000/1000 | 824/1000 | 0.98 | 1.00 |

Average F1 is the mean of the seven per-field F1 values. SFT fixed 1,865 field values that the baseline got wrong and broke 41 that it got right. Four of the five layouts score between 196 and 199 invoices out of 200 with all fields correct, and layout 4 scores 34 out of 200. Without the GST-only layout (200 rows), all-correct is 625 of 800. The baseline is not fully repeatable: rerunning it on 300 invoices changed 8 answers, possibly because of 16-bit arithmetic with long prompts, so its numbers can move slightly between runs. Results with DPO and on the test set will be added here.

## Known limitations

The data is synthetic and built from 50 templates, so these results test how well the model reads these layouts and not how it performs on real invoices. The amounts in the dataset are not arithmetically consistent (subtotal plus tax does not equal total), so arithmetic cannot be used as a correctness check. The input is the dataset's own noisy page text and not the output of our own OCR. Only exact duplicates were checked between splits, not near duplicates. Decoding is greedy. Few-shot baselines depend strongly on which examples are shown.

One layout in the development set is a clear failure. On layout 4 the SFT model gets the total right in only 34 of 200 invoices, even though the total is in the text. In the 54-invoice subset we inspected, every miss was a null written in place of the total. The two-shot baseline gets 52 of 200 on the same field, so SFT is worse than the baseline there. We ruled out a wrong label, a title prefix on the total line, and a missing line. The cause is unknown.

The parsing code can raise an error on a date that matches the pattern but does not exist, such as 31-Feb-2020. This did not occur on the 10,000 files.

## Files

parsers.py cleans the labels, eval_utils.py scores the outputs, schema.json describes the output format, and tests/ holds the parser tests that run on every push. The notebooks are numbered in the order they were run: 01_data_prep, 02_baseline_eval, 03_sft, 03b_sft_analysis, 04_full_dev_eval, 05_dpo_pairs, 06_dpo_train and 07_dpo_eval.
