"""Render the README interval plot with the Python standard library."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def chart():
    intervals = json.loads((ROOT/'artifacts/scientific_benchmark_v5/summary.json').read_text())['paired_intervals_pp']
    headline = json.loads((ROOT/'artifacts/citestrata/direct_interval.json').read_text())
    rows = [
        ('Reranking + diversity', 'relative to dense retrieval', intervals['tuned_mmr_vs_tuned_dense']),
        ('Adaptive expansion', 'relative to reranking + diversity', intervals['adaptive_vs_tuned_mmr']),
        ('Combined change', 'relative to dense retrieval', headline),
    ]
    out = ['''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 438" width="1100" height="438" role="img" aria-labelledby="title desc">
<title id="title">Answer F1 gains with the same Qwen3-4B reader</title>
<desc id="desc">Paired paper bootstrap estimates. The combined change is 5.31 points, with a 95% interval from 3.72 to 6.94.</desc>
<rect width="1100" height="438" rx="14" fill="#f8f8f3"/>
<g font-family="Arial, sans-serif" fill="#173b37">
<text x="36" y="40" font-size="16" font-weight="bold" letter-spacing="2" fill="#17725e">CITESTRATA   /   QASPER TEST</text>
<text x="36" y="86" font-family="Georgia,serif" font-size="36">What changed with the same reader?</text>
<text x="1060" y="85" font-size="18" text-anchor="end">1,451 questions  ·  416 papers</text>
<path d="M36 107H1060" stroke="#bdcfc8"/>
<rect x="18" y="278" width="1064" height="76" rx="7" fill="#e2f0e9"/>
<text x="36" y="136" font-size="16" fill="#516b68">Pipeline change</text>
<text x="372" y="136" font-size="16" fill="#516b68">Change in Answer F1 (points)</text>
<text x="1060" y="136" text-anchor="end" font-size="16" fill="#516b68">Estimate and 95% interval</text>''']
    for k in range(8):
        x = 372+64*k
        color = '#819895' if not k else '#cedbd5'
        out.append(f'<path d="M{x} 150V354" stroke="{color}"/><text x="{x}" y="377" font-size="16" text-anchor="middle">{k}</text>')
    for i, (name, comparison, data) in enumerate(rows):
        y = 176 + 70*i
        delta, lo, hi = (data[k] for k in ('delta_pp', 'low_pp', 'high_pp'))
        x, a, b = (372 + v*64 for v in (delta, lo, hi))
        ink = '#09664e' if i==2 else '#345b75'
        out.append(f'''<text x="36" y="{y-2}" font-size="21" font-weight="bold">{name}</text>
<text x="36" y="{y+21}" font-size="16" fill="#4a605f">{comparison}</text>
<path d="M{a} {y}H{b} M{a} {y-8}v16 M{b} {y-8}v16" stroke="{ink}" stroke-width="3"/>
<circle cx="{x}" cy="{y}" r="9" fill="{ink}" stroke="white" stroke-width="2"/>
<text x="1060" y="{y+7}" font-size="20" text-anchor="end" fill="{ink}"><tspan font-weight="bold">+{delta:.2f}</tspan>  [{lo:.2f}, {hi:.2f}]</text>''')
    out.append('''<text x="36" y="414" font-size="16" fill="#516b68">Paired bootstrap  ·  4,000 resamples by paper  ·  The combined interval uses the direct paired comparison.</text>
</g></svg>''')
    return '\n'.join(out)+'\n'


if __name__ == '__main__':
    (ROOT/'docs/figures/answer-f1.svg').write_text(chart(), encoding='utf-8')
