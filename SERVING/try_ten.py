import json, time, urllib.request

with open('D:/invoice-api/sft_test.jsonl') as f:
    rows = [json.loads(line) for line in f]

head = 'Extract the invoice fields as JSON.\n\nInvoice:\n'
tail = '\n\nJSON:'
fields = ['invoice_number', 'invoice_date', 'due_date', 'subtotal', 'tax', 'total', 'currency']

sample = list(range(0, 1000, 100))
texts = [rows[k]['prompt'][len(head):-len(tail)] for k in sample]
requests = [urllib.request.Request('http://127.0.0.1:8000/extract', data=json.dumps({'text': t}).encode(), headers={'Content-Type': 'application/json'}) for t in texts]

print('sending', len(requests), 'requests, nothing is printed until all are done')
start = time.time()
replies = [json.loads(urllib.request.urlopen(r).read().decode()) for r in requests]
total = time.time() - start

labels = [json.loads(rows[k]['completion']) for k in sample]
ok = [rep['result'] is not None and all(rep['result'].get(f, 'MISSING') == lab[f] for f in fields) for rep, lab in zip(replies, labels)]

print('layouts:', [rows[k]['template'] for k in sample])
print('seconds per request (measured by the server):', [rep['seconds'] for rep in replies])
print('total seconds:', round(total, 1), '| average per request:', round(total / len(replies), 1))
print('all correct:', sum(ok), 'of', len(ok), '(the Colab CPU run on the same 10 invoices gave 6 of 10)')
