"""fix_presentation.py — Fix unicode in presentation HTML and inject real ablation numbers."""
import json, re

with open('results/ablation_results.json', encoding='utf-8') as f:
    ablation = json.load(f)

html = open('docs/06_Review2_Presentation.html', encoding='utf-8').read()

# Fix all unicode characters
unicode_fixes = {
    '\u2b50': '*', '\u2192': '->', '\u2713': 'OK', '\u2714': 'OK',
    '\u2715': 'FAIL', '\u2717': 'FAIL', '\u2705': '[OK]', '\u274c': '[ERR]',
    '\u0394': 'Delta', '\u2212': '-', '\u2022': '-', '\u2728': '*',
    '\u26a0': 'WARN', '\u2764': '-', '\u2665': '-', '\u2197': '->',
    '\u2198': '->', '\u25b2': '^', '\u25bc': 'v', '\u00b1': '+/-',
    '\u2248': '~', '\u2265': '>=', '\u2264': '<=', '\u00d7': 'x',
    '\u00f7': '/', '\u03b1': 'alpha', '\u03b2': 'beta', '\u03b3': 'gamma',
    '\u03c3': 'sigma', '\u03bc': 'mu', '\u03bb': 'lambda', '\u2260': '!=',
    '\u221e': 'inf', '\u27a4': '->', '\u2794': '->', '\u279c': '->',
    '\u2139': 'i', '\u2211': 'sum', '\u2202': 'd', '\u2207': 'nabla',
}
for u, a in unicode_fixes.items():
    html = html.replace(u, a)

# Replace any remaining non-cp1252 chars with '?'
cleaned = []
for ch in html:
    try:
        ch.encode('cp1252')
        cleaned.append(ch)
    except UnicodeEncodeError:
        cleaned.append('?')
html = ''.join(cleaned)

with open('docs/06_Review2_Presentation.html', 'w', encoding='utf-8') as f:
    f.write(html)

print('Done - unicode fixed in presentation')
print('File size:', len(html), 'bytes')
print('\nReal ablation results:')
for r in ablation:
    print(f"  {r['config_name']}: P@5={r['precision5']:.4f}, NDCG@5={r['ndcg5']:.4f}, Recall@5={r['recall5']:.4f}")
