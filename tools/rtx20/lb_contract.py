#!/usr/bin/env python3
"""Check that a running server can sit behind a load balancer written for vLLM. usage: lb_contract.py http://host:port [model]

Standard library only. Exit code 1 if anything fails."""
import json, re, sys, urllib.error, urllib.request

BASE = sys.argv[1].rstrip('/')
bad = []


def call(path, body=None, timeout=300):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(BASE + path, data, {'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def check(name, ok, info=''):
    print('OK  ' if ok else 'BAD ', name, '|', str(info)[:160], flush=True)
    if not ok:
        bad.append(name)


status, text = call('/health')
check('health answers 200', status == 200, status)
status, text = call('/v1/models')
row = json.loads(text)['data'][0]
MODEL = sys.argv[2] if len(sys.argv) > 2 else row['id']
check('model is listed under its name', any(r['id'] == MODEL for r in json.loads(text)['data']), MODEL)
check('models reports max_model_len', isinstance(row.get('max_model_len'), int) and row['max_model_len'] > 0, row.get('max_model_len'))


def chat(text='How many bottles are 17 boxes of 24 plus 9 loose ones? End with the number.', **extra):
    body = {'model': MODEL, 'messages': [{'role': 'user', 'content': text}], 'max_tokens': 3000, 'temperature': 0, **extra}
    status, out = call('/v1/chat/completions', body)
    if status != 200:
        return status, '', out
    m = json.loads(out)['choices'][0]['message']
    return status, m.get('reasoning_content') or '', m.get('content') or ''


kw = lambda **k: {'chat_template_kwargs': k}
for name, extra, thinks in [
        ('effort off in chat_template_kwargs', kw(reasoning_effort='off'), False),
        ('effort low in chat_template_kwargs', kw(reasoning_effort='low'), True),
        ('effort high in chat_template_kwargs', kw(reasoning_effort='high'), True),
        ('effort off at top level', {'reasoning_effort': 'off'}, False),
        ('effort high at top level', {'reasoning_effort': 'high'}, True),
        ('enable_thinking false', kw(enable_thinking=False), False),
        ('enable_thinking true', kw(enable_thinking=True), True)]:
    status, think, answer = chat(**extra)
    check(name, status == 200 and '417' in answer and bool(think) == thinks and '<think' not in answer, f'{status}, {len(think)} chars of thinking, {answer[-60:]!r}')

HARD = 'Find every way to write 210 as a sum of two or more consecutive positive integers. Check each one.'
_, free, _ = chat(HARD, **kw(reasoning_effort='high'), thinking_token_budget=2000)
status, short, answer = chat(HARD, **kw(reasoning_effort='high'), thinking_token_budget=40)
check('thinking_token_budget is obeyed', status == 200 and len(free) > 600 and len(short) < 300 and bool(answer), f'budget 2000: {len(free)} chars, budget 40: {len(short)} chars')

for name, extra in [('contradiction gives 400', kw(enable_thinking=True, reasoning_effort='off')),
                    ('unknown effort gives 400', kw(reasoning_effort='banana'))]:
    status, _, out = chat(**extra)
    check(name, status == 400, f'{status} {out}')
# Clients send a reply back the way it arrived, nulls included.
TOOLS = [{'type': 'function', 'function': {'name': 'get_weather', 'description': 'Look up the weather', 'parameters': {
    'type': 'object', 'properties': {'city': {'type': 'string'}}, 'required': ['city']}}}]
ASK = {'role': 'user', 'content': 'What is the weather in Taipei right now?'}
CALL = {'id': 'call_1', 'type': 'function', 'function': {'name': 'get_weather', 'arguments': '{"city": "Taipei"}'}}
for name, turn in [('tool result after a reply with nulls', {'content': None, 'reasoning_content': None, 'reasoning': None, 'refusal': None, 'name': None, 'tool_calls': [CALL]}),
                   ('tool result after a reply with thinking', {'content': '', 'reasoning_content': 'I need the tool.', 'reasoning': 'I need the tool.', 'tool_calls': [CALL]})]:
    status, out = call('/v1/chat/completions', {'model': MODEL, 'tools': TOOLS, 'max_tokens': 600, 'temperature': 0, **kw(reasoning_effort='low'), 'messages': [
        ASK, {'role': 'assistant', **turn}, {'role': 'tool', 'tool_call_id': 'call_1', 'content': '{"temp_c": 27}'}]})
    check(name, status == 200 and '27' in out, f'{status} {out}')
status, out = call('/v1/chat/completions', {'model': MODEL, 'max_tokens': 300, 'temperature': 0, **kw(reasoning_effort='off'), 'messages': [
    {'role': 'user', 'content': 'My code word is walnut.'}, {'role': 'assistant', 'content': 'Noted.', 'tool_calls': None, 'reasoning_content': None},
    {'role': 'user', 'content': 'What is my code word?'}]})
check('history with tool_calls null', status == 200 and 'walnut' in out.lower(), f'{status} {out}')
status, out = call('/v1/chat/completions', {'model': MODEL, 'messages': [{'role': 'user'}], 'max_tokens': 5})
check('message without content gives 400', status == 400, f'{status} {out}')
status, out = call('/v1/chat/completions', {'model': MODEL, 'messages': [{'role': 'narrator', 'content': 'hi'}], 'max_tokens': 5})
check('unknown role gives 400', status == 400, f'{status} {out}')

status, out = call('/v1/chat/completions', {'model': MODEL, 'messages': [{'role': 'user', 'content': 'Say hi.'}], 'max_tokens': 20, 'stream': True,
                                            'stream_options': {'include_usage': True}, **kw(reasoning_effort='off')})
check('stream ends with usage and [DONE]', status == 200 and '"completion_tokens"' in out and out.rstrip().endswith('data: [DONE]'), status)
status, out = call('/metrics')
check('metrics has the running and waiting gauges', status == 200 and all(re.search(rf'^llamacpp:{k} ', out, re.M) for k in ('requests_processing', 'requests_deferred')), status)

print('RESULT', len(bad), 'bad', bad)
sys.exit(bool(bad))
