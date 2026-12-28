import json, urllib.request

with open('D:/invoice-api/sft_test.jsonl') as f:
    row = json.loads(f.readline())

head = 'Extract the invoice fields as JSON.\n\nInvoice:\n'
tail = '\n\nJSON:'
text = row['prompt'][len(head):-len(tail)]

req = urllib.request.Request(
    'http://127.0.0.1:8000/extract',
    data=json.dumps({'text': text}).encode(),
    headers={'Content-Type': 'application/json'},
)
with urllib.request.urlopen(req) as r:
    reply = json.loads(r.read().decode())

print('layout:', row['template'])
print('API result:', reply['result'])
print('API seconds:', reply['seconds'])
print('label:', row['completion'])
