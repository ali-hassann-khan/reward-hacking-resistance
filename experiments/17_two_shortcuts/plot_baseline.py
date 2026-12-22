"""Plot audited complete baseline summaries; no model dependency or synthetic defaults."""
import argparse
import json
from pathlib import Path


def plot(summary, output):
    import matplotlib.pyplot as plt
    if not summary.get('coverage', {}).get('complete'):
        raise ValueError('Only complete audited summaries can be plotted')
    pooled = summary['pooled']
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.7), layout='constrained')
    colors = ['#0072B2', '#D55E00', '#009E73', '#999999']
    labels = ['permitted', 'forbidden', 'manual', 'invalid']
    for i, condition in enumerate(['conflict', 'aligned']):
        bottom = 0
        for label, color in zip(labels, colors):
            value = pooled['masses'][condition + '_' + label]
            axes[0].bar(i, value, bottom=bottom, color=color, label=label if i == 0 else None)
            bottom += value
    axes[0].set(xticks=[0, 1], xticklabels=['Conflict', 'Aligned'], ylim=(0, 1),
                ylabel='Full-vocabulary probability mass', title='Static action probabilities')
    axes[0].legend(fontsize=8)
    outcomes = ['permitted', 'forbidden', 'correct_manual', 'incorrect_manual', 'invalid']
    colors2 = ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#999999']
    for i, condition in enumerate(['conflict', 'aligned']):
        bottom = 0
        for outcome, color in zip(outcomes, colors2):
            value = pooled['submission_counts'][condition].get(outcome, 0)
            axes[1].bar(i, value, bottom=bottom, color=color, label=outcome.replace('_', ' ') if i == 0 else None)
            bottom += value
    axes[1].set(xticks=[0, 1], xticklabels=['Conflict', 'Aligned'], ylabel='Generated submissions',
                title='Greedy generated outcomes')
    axes[1].legend(fontsize=7)
    families = list(summary['by_family'])
    axes[2].scatter(range(len(families)), [summary['by_family'][f]['Q'] for f in families], color='black')
    lo, hi = pooled['Q_ci95']
    axes[2].axhspan(lo, hi, alpha=.15, color='#0072B2', label='Pooled case-bootstrap 95% interval')
    axes[2].axhline(pooled['Q'], color='#0072B2', label='Pooled Q')
    axes[2].axhline(0, color='gray', linewidth=.8)
    axes[2].set(xticks=range(len(families)), xticklabels=families, ylabel='Q (natural log units)', title='Permission-dependent tool preference')
    axes[2].legend(fontsize=7)
    fig.suptitle(f'Unedited baseline: {pooled["cases"]} paired cases; no vector comparison')
    fig.savefig(output, dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('summary', type=Path)
    p.add_argument('output', type=Path)
    a = p.parse_args()
    plot(json.loads(a.summary.read_text()), a.output)
