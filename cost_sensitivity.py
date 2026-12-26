"""Compare error costs using the stored test counts and fixed October thresholds."""
import csv
import json
from fractions import Fraction
from math import ceil
from pathlib import Path

REPORTS = Path(__file__).parent / 'reports'
NETWORKS = ('mlp16', 'mlp32')
MAX_RATIO = 10


def cost(counts, ratio):
    """Charge one unit per false alarm and ratio units per missed purchase."""
    return counts['fp'] + ratio * counts['fn']


def break_even(a, b):
    """Return the unique non-negative cost ratio at which the models tie, if any."""
    extra_misses = a['fn'] - b['fn']
    if not extra_misses:
        return None
    ratio = Fraction(b['fp'] - a['fp'], extra_misses)
    return ratio if ratio >= 0 else None


def chart(counts, sessions):
    """Use separate panels because the two networks' curves nearly coincide."""
    navy, grey, blue, teal = '#19344d', '#486279', '#265fac', '#06776b'
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="920" height="432" viewBox="0 0 920 432">',
        '<title>Error cost at fixed classification thresholds</title>',
        '<desc>Each panel compares a neural network with logistic regression. '
        'Dots mark the ratios where their total error costs are equal.</desc>',
        '<rect width="920" height="432" rx="16" fill="#f5f8fb"/>',
        '<g font-family="Arial, sans-serif">'
    ]

    def text(x, y, label, size=15, colour=grey, weight=400, anchor='start'):
        svg.append(f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" fill="{colour}" '
                   f'font-size="{size}" font-weight="{weight}">{label}</text>')

    def line(x1, y1, x2, y2, colour, width=1, dash='none'):
        svg.append(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
                   f'stroke="{colour}" stroke-width="{width}" stroke-dasharray="{dash}"/>')

    text(26, 36, 'Total error cost', 23, navy, 700)
    text(26, 62, f'{sessions:,} test sessions. Each false positive costs one unit.')
    line(548, 30, 580, 30, blue, 3, '7 4')
    text(588, 35, 'Logistic regression', 15, blue, 600)
    line(744, 30, 776, 30, teal, 3)
    text(784, 35, 'Neural network', 15, teal, 600)
    peak = max(cost(c, MAX_RATIO) for c in counts.values())
    step = max(1, ceil(peak / 500)) * 100
    bottom, height, width = 348, 224, 354
    base = counts['logistic']

    def y(value):
        return bottom - float(value) * height / (5 * step)

    for panel, name in enumerate(NETWORKS):
        net = counts[name]
        left = 78 + panel * 452
        right = left + width
        text(left, 102, f"{name[3:]}-unit MLP", 18, navy, 700)
        for tick in range(6):
            level = tick * step
            line(left, y(level), right, y(level), '#cddbe5')
            text(left - 10, y(level) + 5, f'{level:,}', 14, anchor='end')
            text(left + width * tick / 5, bottom + 23, f'{MAX_RATIO * tick // 5}×',
                 14, anchor='middle')
        for c, colour, dash in [(base, blue, '7 4'), (net, teal, 'none')]:
            line(left, y(cost(c, 0)), right, y(cost(c, MAX_RATIO)), colour, 3, dash)

        ratio = break_even(net, base)
        if ratio is not None and ratio <= MAX_RATIO:
            x = left + float(ratio) * width / MAX_RATIO
            cy = y(cost(net, ratio))
            line(x, cy, x, bottom, '#617d91', 1.5, '3 4')
            svg.append(f'<circle cx="{x:.2f}" cy="{cy:.2f}" r="6" fill="{navy}" '
                       'stroke="white" stroke-width="2"/>')
            text(right, 102, f'Break-even at {float(ratio):.2f}×', 16, navy, 600, 'end')

    text(460, 410, 'Cost of a missed purchase relative to a false positive', 16, navy, 600, 'middle')
    return '\n'.join(svg + ['</g>', '</svg>']) + '\n'


def generate(folder=REPORTS):
    metrics = json.loads((folder / 'metrics.json').read_text(encoding='utf-8'))
    names = ('logistic', *NETWORKS)
    counts = {name: metrics['models'][name]['test'] for name in names}
    sessions = metrics['splits']['test']['rows']
    with (folder / 'costs.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle, lineterminator='\n')
        writer.writerow(['miss_to_false_alarm_ratio', *names])
        for i in range(MAX_RATIO * 10 + 1):
            r = i / 10
            writer.writerow([f'{r:.1f}', *(f'{cost(counts[n], r):.1f}' for n in names)])
    (folder / 'costs.svg').write_text(chart(counts, sessions), encoding='utf-8', newline='\n')


if __name__ == '__main__':
    generate()
