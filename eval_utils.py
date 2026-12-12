import json

FIELDS = ["invoice_number", "invoice_date", "due_date",
          "subtotal", "tax", "total", "currency"]


def extract_json(text):
    start = text.find("{")
    if start == -1:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def score_row(pred_text, expected_text):
    expected = json.loads(expected_text)
    pred = extract_json(pred_text)
    result = {"valid": pred is not None, "expected": expected, "predicted": pred}
    for field in FIELDS:
        result[field] = pred is not None and pred.get(field, "MISSING") == expected[field]
    result["all_correct"] = all(result[f] for f in FIELDS)
    return result


def generate_batch(model, tokenizer, prompts, max_new_tokens=120):
    assert tokenizer.padding_side == "left", "set tokenizer.padding_side = 'left'"
    enc = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
    out = model.generate(
        **enc,
        do_sample=False,
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.pad_token_id,
    )
    new_tokens = out[:, enc["input_ids"].shape[1]:]
    return tokenizer.batch_decode(new_tokens, skip_special_tokens=True)


def run_eval(model, tokenizer, rows, batch_size=8, max_new_tokens=120):
    from tqdm.auto import tqdm
    results = []
    for i in tqdm(range(0, len(rows), batch_size)):
        batch = rows[i:i + batch_size]
        texts = generate_batch(model, tokenizer, [r["prompt"] for r in batch], max_new_tokens)
        for r, text in zip(batch, texts):
            s = score_row(text, r["completion"])
            s.update({"file": r["file"], "template": r["template"], "pred": text})
            results.append(s)
    return results


def summarize(results):
    n = len(results)
    summary = {
        "n": n,
        "valid": sum(r["valid"] for r in results) / n,
        "all_correct": sum(r["all_correct"] for r in results) / n,
    }
    for field in FIELDS:
        tp = fp = fn = 0
        for r in results:
            expected = r["expected"][field]
            predicted = r["predicted"].get(field) if r["predicted"] is not None else None
            if predicted is not None and predicted == expected:
                tp += 1
            elif predicted is not None:
                fp += 1
            if expected is not None and predicted != expected:
                fn += 1
        precision = tp / (tp + fp) if tp + fp else None
        recall = tp / (tp + fn) if tp + fn else None
        f1 = None
        if precision is not None and recall is not None and precision + recall > 0:
            f1 = 2 * precision * recall / (precision + recall)
        summary[field] = {
            "exact": sum(r[field] for r in results) / n,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    return summary


def print_summary(s):
    print(f"rows: {s['n']} | valid JSON: {s['valid']:.2f} | all correct: {s['all_correct']:.2f}")
    print(f"{'field':15s} {'exact':>6s} {'prec':>6s} {'recall':>6s} {'f1':>6s}")
    for field in FIELDS:
        m = s[field]
        cells = [m["exact"], m["precision"], m["recall"], m["f1"]]
        print(f"{field:15s}" + "".join(f"{c:6.2f}" if c is not None else "   n/a" for c in cells))
