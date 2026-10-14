"""Draw the Geo3K reference-run figures from geo3k-v3-curves.json.

    python docs/images/make_geo3k_figures.py

Writes geo3k-v3-heldout.{pdf,svg} and geo3k-v3-training.{pdf,svg} next to
this file. Needs matplotlib and an Arial-compatible font (Arial, Helvetica
or Liberation Sans).
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / 'geo3k-v3-curves.json').read_text())
PURPLE, BLUE, ORANGE = '#483e8c', '#1b76d2', '#dc8969'
WINDOW = 16  # moving-average window for per-update training metrics

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'Liberation Sans'],
    'font.size': 11,
    'axes.labelsize': 11,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'axes.edgecolor': 'black',
    'axes.linewidth': 0.8,
    'xtick.color': 'black',
    'ytick.color': 'black',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'svg.fonttype': 'none',  # keep text as text in SVG
    'pdf.fonttype': 42,
})


def style(ax, yticks):
  ax.set_yticks(yticks)
  ax.set_ylim(yticks[0], yticks[-1])
  ax.set_xlim(-6, 390)  # room for the end markers
  ax.set_xticks(range(0, 385, 48))
  ax.grid(True, linestyle='--', linewidth=0.5, color='#c8c8c8')
  ax.set_axisbelow(True)
  ax.set_xlabel('Optimizer update (48 updates = 1 pass over the training set)')


def moving_average(values, window=WINDOW):
  out = []
  for i in range(len(values)):
    chunk = values[max(0, i - window + 1):i + 1]
    out.append(sum(chunk) / len(chunk))
  return out


def save(fig, name):
  for suffix in ('pdf', 'svg'):
    fig.savefig(HERE / f'{name}.{suffix}', bbox_inches='tight', pad_inches=0.02)
  plt.close(fig)


# Figure 1: held-out accuracy, one point per evaluated checkpoint (unsmoothed).
total = DATA['heldout_total']
steps = sorted(int(step) for step in DATA['heldout_correct'])
accuracy = [100 * DATA['heldout_correct'][str(step)] / total for step in steps]
fig, ax = plt.subplots(figsize=(7.0, 3.0))
ax.axhline(accuracy[0], color='black', linewidth=0.8, linestyle='--')
ax.text(384, accuracy[0] + 0.6, f'base model ({accuracy[0]:.1f}%)', fontsize=10,
        ha='right', va='bottom')
ax.plot(steps, accuracy, color=PURPLE, linewidth=1.6, marker='o', markersize=3.5)
best = accuracy.index(max(accuracy))
ax.annotate(f'best: {accuracy[best]:.1f}%', (steps[best], accuracy[best]),
            xytext=(steps[best] - 76, 77.2), fontsize=10,
            arrowprops={'arrowstyle': '-', 'color': 'black', 'linewidth': 0.6})
ax.annotate(f'final: {accuracy[-1]:.1f}%', (384, accuracy[-1]), xytext=(318, 68.5),
            fontsize=10, arrowprops={'arrowstyle': '-', 'color': 'black', 'linewidth': 0.6})
style(ax, [55, 60, 65, 70, 75, 80])
ax.set_ylabel('Held-out accuracy (%)')
save(fig, 'geo3k-v3-heldout')

# Figure 2: training reward and answer length.
updates = list(range(1, len(DATA['train']['reward']) + 1))
fig, (left, right) = plt.subplots(1, 2, figsize=(7.0, 2.7))
for key, color, label in (('answer_accuracy', ORANGE, 'answer accuracy'),
                          ('reward', BLUE, 'total reward')):
  values = DATA['train'][key]
  left.plot(updates, values, color=color, linewidth=0.6, alpha=0.3)
  left.plot(updates, moving_average(values), color=color, linewidth=1.8, label=label)
style(left, [-0.2, 0.0, 0.2, 0.4, 0.6, 0.8])
left.set_xticks(range(0, 385, 96))
left.set_ylabel('Mean over 256 answers')
left.set_xlabel('Optimizer update')
left.legend(loc='lower right', frameon=False)
left.set_title('(a) Training reward', fontsize=11)

lengths = DATA['train']['mean_length']
right.plot(updates, lengths, color=PURPLE, linewidth=0.6, alpha=0.3)
right.plot(updates, moving_average(lengths), color=PURPLE, linewidth=1.8)
style(right, [0, 1000, 2000, 3000])
right.set_xticks(range(0, 385, 96))
right.set_yticklabels(['0', '1k', '2k', '3k'])
right.set_ylabel('Tokens')
right.set_xlabel('Optimizer update')
right.set_title('(b) Mean answer length', fontsize=11)
fig.tight_layout(w_pad=2.0)
save(fig, 'geo3k-v3-training')
