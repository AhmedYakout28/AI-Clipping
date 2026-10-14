import requests, json

img = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII='
print('--- Test 1: format json + images ---')
r = requests.post('http://127.0.0.1:11434/api/chat', json={
    'model': 'qwen3-vl:4b',
    'messages': [{
        'role': 'user',
        'content': 'Rate these 3 frames. Return JSON with visual_score.',
        'images': [img, img, img]
    }],
    'stream': False,
    'format': 'json',
    'think': False,
    'options': {'temperature': 0.1, 'num_predict': 100}
})
print('Result 1:', r.status_code, r.text[:300])

print('--- Test 2: vision.py exact payload without think:False ---')
r2 = requests.post('http://127.0.0.1:11434/api/chat', json={
    'model': 'qwen3-vl:4b',
    'messages': [{
        'role': 'user',
        'content': 'Rate frames',
        'images': [img, img]
    }],
    'stream': False,
    'format': 'json',
    'options': {'temperature': 0.1}
})
print('Result 2:', r2.status_code, r2.text[:300])
