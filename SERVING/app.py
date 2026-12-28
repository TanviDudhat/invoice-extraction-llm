import os, json, time, torch
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

MODEL_ID = 'Qwen/Qwen2.5-0.5B'
ADAPTER_DIR = os.environ.get('ADAPTER_DIR', '/adapter')
HEAD = 'Extract the invoice fields as JSON.\n\nInvoice:\n'
TAIL = '\n\nJSON:'

tok = AutoTokenizer.from_pretrained(MODEL_ID)
tok.padding_side = 'left'
base = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32)
model = PeftModel.from_pretrained(base, ADAPTER_DIR)
model.eval()

app = FastAPI(title='Invoice field extraction')


class Invoice(BaseModel):
    text: str


# same logic as extract_json in eval_utils.py
def extract_json(text):
    start = text.find('{')
    if start == -1:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


@app.get('/health')
def health():
    return {'status': 'ok'}


@app.post('/extract')
def extract(invoice: Invoice):
    start = time.time()
    enc = tok(HEAD + invoice.text + TAIL, return_tensors='pt')
    out = model.generate(**enc, do_sample=False, max_new_tokens=120, pad_token_id=tok.pad_token_id)
    raw = tok.decode(out[0, enc['input_ids'].shape[1]:], skip_special_tokens=True)
    return {'result': extract_json(raw), 'raw': raw, 'seconds': round(time.time() - start, 2)}
