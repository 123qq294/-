import requests, json

# ==== 翻译测试 ====
sentences = ['I like blue.', 'How are you?', 'Hello world.', 'Can you help me?']
translate_results = []
for s in sentences:
    print(f'--- 原文: {s} ---')
    r = requests.post('http://127.0.0.1:5000/api/translate', json={'text': s}, timeout=60)
    data = r.json()
    if data.get('success'):
        t = data['translation']
        ti = data['tokens_in']
        to = data['tokens_out']
        print(f'  译文: {t}  (in={ti}, out={to})')
        translate_results.append({'source': s, 'translation': t, 'tokens_in': ti, 'tokens_out': to})
    else:
        print(f'  失败: {data}')
        translate_results.append({'source': s, 'error': str(data)})
    print()

# ==== BLEU 评估 ====
print('===== BLEU 评估 (limit=500) =====')
r = requests.post('http://127.0.0.1:5000/api/evaluate', json={'limit': 500}, timeout=600)
data = r.json()
if data.get('success'):
    ev = data['evaluation']
    print(f'  BLEU score: {ev["score"]:.2f}')
    print(f'  brevity penalty: {ev["bp"]:.4f}')
    print(f'  sys_len/ref_len: {ev["sys_len"]}/{ev["ref_len"]}')
    print(f'  precisions (1-4): {ev["precisions"]}')
    print(f'  limit: {ev["limit"]}')
    print()
    print('  --- 样本 ---')
    for sm in ev['samples'][:5]:
        print(f'  源: {sm["source"]}')
        print(f'  模型: {sm["prediction"]}')
        print(f'  参考: {sm["reference"]}')
        print()
else:
    print(f'  失败: {data}')

# 保存完整结果
full = {
    'translate': translate_results,
    'bleu': data.get('evaluation', data)
}
with open('evaluation_results.json', 'w', encoding='utf-8') as f:
    json.dump(full, f, indent=2, ensure_ascii=False)
print('完整结果已保存到 evaluation_results.json')
