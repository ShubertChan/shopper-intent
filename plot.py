"""Render the experiment summary for GitHub without a plotting dependency."""
import json
from pathlib import Path
from xml.sax.saxutils import escape


def draw(metrics):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 322" width="920" height="322">',
           '<title>Average precision by candidate and month</title>',
           '<rect width="920" height="322" fill="#f5f8fb" rx="16"/>']

    def text(x, y, value, size=15, colour='#19344d', weight=400):
        svg.append(f'<text x="{x}" y="{y}" fill="{colour}" font-family="Arial, sans-serif" '
                   f'font-size="{size}" font-weight="{weight}">{escape(value)}</text>')

    def bar(x, y, v, colour, scale):
        width = v * scale
        svg.append(f'<rect x="{x}" y="{y}" width="{width:.2f}" height="15" fill="{colour}" rx="3"/>')
        text(x + width + 8, y + 13, f'{v:.3f}', 14, weight=600)

    blue, green = '#265fac', '#06776b'
    text(26, 36, 'Average precision', 22, weight=700)
    text(26, 62, 'October validation', 15, blue, 600)
    text(200, 62, 'November + December test', 15, green, 600)
    for idx, (name, model) in enumerate(metrics['models'].items()):
        y = 88 + 66 * idx
        label = {'logistic': 'Logistic', 'mlp16': 'MLP 16', 'mlp32': 'MLP 32'}[name]
        text(26, y + 23, label, 16, weight=600)
        bar(126, y, model['validation_ap'], blue, 940)
        bar(126, y + 21, model['test']['ap'], green, 940)
    svg.append('<path d="M533 24V292" stroke="#c8d6e1"/>')
    text(562, 36, 'Selected model by month', 20, weight=700)
    text(562, 62, 'Test AP', 15, green, 600)
    text(669, 62, 'Purchase rate', 15, '#606f80', 600)
    for idx, (month, row) in enumerate(metrics['by_month'].items()):
        y = 88 + idx * 85
        text(562, y + 23, month, 16, weight=600)
        bar(612, y, row['ap'], green, 650)
        bar(612, y + 21, row['prevalence'], '#77889c', 650)
    text(26, 298, 'Higher is better. Each pair of bars starts at zero.', 14, '#496078')
    text(562, 269, 'Test sessions', 14, '#496078')
    text(562, 297, f"{metrics['splits']['test']['rows']:,}", 22, weight=700)
    return '\n'.join(svg + ['</svg>']) + '\n'


if __name__ == '__main__':
    folder = Path(__file__).parent / 'reports'
    summary = json.loads((folder / 'metrics.json').read_text(encoding='utf-8'))
    (folder / 'comparison.svg').write_text(draw(summary), encoding='utf-8')
