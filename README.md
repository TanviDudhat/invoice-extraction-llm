# Invoice field extraction with a fine-tuned LLM

**[Open the interactive project guide](https://tanvidudhat.github.io/invoice-extraction-llm/)**: architecture, data flow, the DPO deep dive, results and a list of abbreviations, all on one page.

[![Preview of the interactive project guide](docs/preview.png)](https://tanvidudhat.github.io/invoice-extraction-llm/)


## Overview

This project extracts seven fields from the noisy page text of an invoice and returns them as JSON: invoice_number, invoice_date (ISO format), due_date (ISO format), subtotal, tax, total and currency (EUR or USD). A field that is not on the invoice must be null. The model is Qwen2.5-0.5B, fine-tuned with LoRA, and it is compared with a few-shot baseline. The vendor name and the line items are not covered in this version.

Status: data preparation, the few-shot baseline, supervised fine-tuning (SFT), two runs of preference tuning (DPO), the final test evaluation, experiment tracking with MLflow and a FastAPI serving app are finished. The Docker image has not been built and run successfully yet (see Serving).

Example page (saved answers of the SFT model on 10 test invoices; it does not run the model): https://tanvidudhat.github.io/invoice-extraction-llm/demo.html

Try the model yourself on your own invoice text (free Colab T4 GPU): [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/TanviDudhat/invoice-extraction-llm/blob/main/try_it.ipynb)

The SFT adapter is published on Hugging Face: https://huggingface.co/tanvi0704/invoice-extraction-qwen2.5-0.5b-lora

## Data

The data is the FATURA dataset (Zenodo record 10371464, version 2, released under CC BY 4.0), described in: Mahmoud Limam, Marwa Dhiaf and Yousri Kessentini, "FATURA: A Multi-Layout Invoice Image Dataset for Document Analysis and Understanding", arXiv:2311.11856, 2023. It has 10,000 synthetic invoices generated from 50 layouts, 200 per layout. Credit goes to the authors of the dataset.

The model input is the dataset's own page text (the OCR-like OTHER field of each annotation), which is noisy. The labels come from the labeled boxes and are cleaned by parsers.py. Training rows where a labeled value does not appear in the input text were dropped (8,000 to 7,668 rows), so the model is not rewarded for guessing.

The split is by layout, so no layout appears in more than one split: 40 layouts for training, 5 for development (layouts 4, 10, 25, 39 and 49) and 5 for test (layouts 2, 7, 12, 32 and 50). Layouts 2 and 7 in the test set are GST-only layouts, where the tax is null. The test set was run once for each of the three models, with the plan and the scoring fixed beforehand.

## Method

The baseline is the base model with two worked examples in the prompt (variant A). SFT trains LoRA adapters (r=16) on the attention projections for one epoch (480 steps, 12.9 minutes on a free Colab T4). DPO continues the SFT adapter on 2,997 preference pairs built from training rows only, each pair differing in one field (a total wrongly written as null, a subtotal copied into the total or the reverse, and a total invented when none is on the invoice). All models are scored with exact match per field, and the main number is the strict one: an invoice counts as all-correct only when all seven fields match, and a missing key counts as wrong. Decoding is greedy. Every experiment, including the failed ones, is recorded in experiments.md.

## Results

On the development set (1,000 invoices, five layouts) the SFT model fully matched 824 invoices and the two-shot baseline matched none. The first DPO run damaged the end of the JSON output and failed. The second DPO run, with 60 steps instead of 188, passed the rule that was set before the runs (more all-correct invoices than SFT, valid JSON on every invoice, more fields fixed than broken). Its dev numbers are optimistic, because the choice of pair types and of run 2 used dev results.

| Development set | Valid JSON | All fields correct | Average F1 | Tax precision |
|---|---|---|---|---|
| Two-shot baseline (A) | 992/1000 | 0/1000 | 0.74 | 0.44 |
| SFT (LoRA) | 1000/1000 | 824/1000 | 0.98 | 1.00 |
| DPO run 1 (188 steps) | 380/1000 | 131/1000 | 0.54 | 0.97 |
| DPO run 2 (60 steps) | 1000/1000 | 850/1000 | 0.99 | 1.00 |

On the test set, which has five layouts the models never saw, the scores are lower, and the two fine-tuned models are tied.

| Test set | Valid JSON | All fields correct | Average F1 | Tax precision |
|---|---|---|---|---|
| Two-shot baseline (A) | 988/1000 | 8/1000 | 0.77 | 0.24 |
| SFT (LoRA) | 1000/1000 | 748/1000 | 0.93 | 0.81 |
| DPO run 2 | 1000/1000 | 748/1000 | 0.93 | 0.81 |

Average F1 is the mean of the seven per-field F1 values. By layout, the number of all-correct invoices out of 200 is shown below.

| Test layout | 2 | 7 | 12 | 32 | 50 |
|---|---|---|---|---|---|
| Two-shot baseline (A) | 0 | 0 | 8 | 0 | 0 |
| SFT | 198 | 195 | 11 | 150 | 194 |
| DPO run 2 | 198 | 195 | 11 | 150 | 194 |

Without the 224 invoices that have a field whose label is not found in the text, SFT and DPO run 2 both get 725 of 776 right and the baseline gets 8 of 776. Without the two GST-only layouts, both get 355 of 600 and the baseline gets 8 of 600. DPO run 2 fixed no field that SFT had wrong and broke one (a tax in layout 12), and 986 of the 1,000 answers are identical to SFT. So the gain DPO showed on the development set did not carry over to the test set. The two layouts where DPO changed the most on dev (4 and 39) are not test layouts, so the test cannot say whether that gain was real there. No output of any model was missing a key, so a lenient score that counts a missing key as null would be identical to the strict score. The baseline has 12 outputs that are not valid JSON, and they count as wrong.

## Known limitations

The data is synthetic and built from 50 templates, so these results test how well the model reads these layouts and not how it performs on real invoices. The amounts in the dataset are not arithmetically consistent (subtotal plus tax does not equal total), so arithmetic cannot be used as a correctness check. The input is the dataset's own noisy page text and not the output of our own OCR. Only exact duplicates were checked between splits, not near duplicates. Decoding is greedy, and each configuration was trained once, so the variation between training runs is not known. The few-shot baseline depends strongly on which examples are shown and is slightly run-dependent.

On the test set, layout 12 is the main failure, with 11 of 200 invoices fully right. In most layout 12 invoices the subtotal and the tax are not in the text (182 unsupported tax fields and 176 unsupported subtotal fields, against 181 and 173 wrong ones for SFT). This is consistent with the model being asked for values that are not there, but we compared counts and not row by row.

In layout 32, SFT gets 150 of 200 right. The tax label is null in all 200 invoices, and in 50 of them the model writes 0 instead. In exactly those 50 invoices the tax appears as a separate block of $0.00 lines under a TAX heading, and in none of the other 150. The link is exact, but we did not change the input to test whether it causes the error. DPO run 2 makes the same 50 errors.

On the development set, one layout was a clear failure for SFT. In layout 4 the SFT model gets the total right in only 34 of 200 invoices, even though the total is in the text, and writes null instead. The two-shot baseline gets 52 of 200 on the same field, so SFT is worse than the baseline there. We ruled out a wrong label, a title prefix on the total line, and a missing line. The cause is unknown. DPO run 2 improved layout 4 to 71 of 200 on dev, but it also made the model leave out the total key in 12 layout 39 invoices instead of writing null. That omission did not appear on the test set.

The parsing code can raise an error on a date that matches the pattern but does not exist, such as 31-Feb-2020. This did not occur on the 10,000 files.

## Model card

The adapters are LoRA weights for Qwen2.5-0.5B (check the base model's licence on its Hugging Face page). They are meant for research and as a portfolio example of extracting seven fields from the page text of these synthetic invoices. They are not meant for real financial documents, and they have not been tested on any layout outside the 50 in FATURA. The SFT and DPO run 2 adapters give the same test results, and SFT is the simpler of the two. The SFT adapter is published on Hugging Face (https://huggingface.co/tanvi0704/invoice-extraction-qwen2.5-0.5b-lora) under the Apache-2.0 license of the base model; the DPO adapters are only stored on Google Drive.

## How to run

There is no single command line for training or evaluation in this project. Everything runs as Colab notebooks, in the order of their numbers, and each notebook is one step. The notebooks expect a Google Drive folder called invoice-extraction-llm (the path is set in the first cell of each notebook as ROOT, so change it if your folder is somewhere else) that holds parsers.py, eval_utils.py, the data in data/processed/ and the results in outputs/. The versions used were transformers 5.24.1, trl 1.19.0 and peft 0.22.0, on a free Colab T4 GPU.

To train, run 03_sft (T4). It first has a short 20-step test run, then the full run with LoRA, one epoch, 480 steps, about 13 minutes, and it saves the adapter to outputs/sft_run1_adapter. The DPO stage is optional and has three steps: 05_dpo_pairs builds the preference pairs (CPU is enough), 06_dpo_train trains the adapter on them (T4, about 3 minutes for run 2; it needs the line !pip install -q trl==1.19.0 followed by Runtime, Restart session), and 07_dpo_eval scores it on the development set (T4).

To evaluate on the development set, run 02_baseline_eval for the few-shot baseline and 04_full_dev_eval for SFT and the baseline on all 1,000 development invoices (T4). The analysis notebook 03b_sft_analysis needs no GPU. To evaluate on the test set, run 08_test_eval (T4, about 36 minutes in total). The test set was meant to be used once, and the result cells of that notebook save their files to outputs/ and would overwrite the saved test results if you run them again.

The seven evaluation results (baseline, SFT, DPO run 1 and run 2 on the development set, and baseline, SFT and DPO run 2 on the test set) are logged to MLflow by 09_mlflow_tracking, which needs no GPU. It reads the saved result files in outputs/ and writes the runs to a SQLite database.

To run the parser tests, use this command in the repository folder:

```
python -m pytest
```

The notebooks were run one by one on Colab and have not been rerun from top to bottom in a fresh session, so exact reproducibility is not claimed.

## Serving

The SERVING/ folder holds a small FastAPI app (app.py) that loads Qwen2.5-0.5B with the SFT adapter once at startup and answers requests on the CPU, in 32-bit numbers. It has two routes: GET /health, and POST /extract, which takes a JSON body such as {"text": "<invoice text>"} and returns the parsed JSON (result), the raw model text (raw) and the seconds the answer took. The prompt, greedy decoding and the limit of 120 new tokens are the same as in the evaluation. The adapter is not in the repository (it is on Hugging Face): the API needs the two files adapter_config.json and adapter_model.safetensors from outputs/sft_run1_adapter, in a folder whose path is given in the ADAPTER_DIR variable.

This is how it was run on Windows with Python 3.12, using PowerShell in a folder that holds app.py, requirements.txt and the adapter folder:

```
python -m venv venv
venv\Scripts\python.exe -m pip install torch==2.14.1
venv\Scripts\python.exe -m pip install -r requirements.txt
$env:ADAPTER_DIR = "adapter"
venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

The first start downloads the base model (about 1 GB) from Hugging Face. try_one.py and try_ten.py are the small scripts used to send test invoices to the running server. They read sft_test.jsonl from a path written inside the scripts (D:/invoice-api/), so change that path first.

On 10 test invoices (indices 0, 100 and so on up to 900, two from each test layout), the API gave 6 fully correct answers, which is the same count as the CPU run of the same model on Colab. For speed, the measurements were made on a laptop with an Intel Core i5-1135G7 (4 cores) and 7.7 GB of RAM, sending one request at a time. Over those 10 requests the average was 22.2 seconds, and eight of them took between 17.3 and 18.9 seconds, while the two first ones (both from layout 12) took 30.5 and 45.0 seconds. The first requests after a start can be much slower: the first measured request took 117 seconds, and two earlier runs, when little memory was free, took 397 and 687 seconds. These are numbers from one machine and one short test, so they are an indication and not a benchmark, and the speed is too slow for a live service.

The Dockerfile in SERVING/ is written but was not completed on this machine. The build ran through the installation steps (torch and the packages) and then stopped at the step that downloads the base model, because the disk Docker uses was full. The image has not been built to the end and the container has not been run, so the Dockerfile is untested. It is meant to be built with docker build -t invoice-api . in the folder that holds the files, and run with the adapter folder mounted at /adapter.

## Files

parsers.py cleans the labels, eval_utils.py scores the outputs, schema.json describes the output format, and tests/ holds the parser tests that run on every push. experiments.md is the log of every experiment. The notebooks are numbered in the order they were run: 01_data_prep, 02_baseline_eval, 03_sft, 03b_sft_analysis, 04_full_dev_eval, 05_dpo_pairs, 06_dpo_train, 07_dpo_eval, 08_test_eval and 09_mlflow_tracking. The SERVING/ folder holds the API (app.py), its requirements.txt, a Dockerfile and two small test scripts. try_it.ipynb in the root of the repository is a small notebook that loads the published adapter and runs it on pasted invoice text. The docs/ folder holds the example page (demo.html and examples.json) and a project guide page (index.html).
