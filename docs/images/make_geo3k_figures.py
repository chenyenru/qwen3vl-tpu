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


def centered_mean(xs, ys, half_width):
  """Mean of the points within +-half_width updates of each point.

  Only where the whole window lies inside the run: truncated windows at the
  ends would average just a couple of points.
  """
  inside = [x for x in xs if xs[0] + half_width <= x <= xs[-1] - half_width]
  means = [
      sum(y for x2, y in zip(xs, ys) if abs(x2 - x) <= half_width)
      / sum(1 for x2 in xs if abs(x2 - x) <= half_width)
      for x in inside
  ]
  return inside, means


def save(fig, name):
  for suffix in ('pdf', 'svg'):
    fig.savefig(HERE / f'{name}.{suffix}', bbox_inches='tight', pad_inches=0.02)
  plt.close(fig)


# Figure 1: held-out accuracy.
steps = sorted(int(step) for step in DATA['heldout_correct'])
correct = [DATA['heldout_correct'][str(step)] for step in steps]
fig, ax = plt.subplots(figsize=(7.0, 3.0))
# Evaluations are 8 updates apart in the first pass and 16 after; a window in
# updates (one pass, centered) weights the passes evenly.
ax.plot(*centered_mean(steps, correct, half_width=24), color=ORANGE,
        linewidth=2.2, label='1-pass centered mean')
ax.plot(steps, correct, color=PURPLE, linewidth=1.6, marker='o', markersize=3.5,
        label='evaluation')
ax.annotate('base model: 350', (0, 350), xytext=(24, 326), fontsize=10,
            arrowprops={'arrowstyle': '-', 'color': 'black', 'linewidth': 0.6})
best = steps[correct.index(max(correct))]
ax.annotate(f'best: {max(correct)}', (best, max(correct)), xytext=(best - 70, 452),
            fontsize=10, arrowprops={'arrowstyle': '-', 'color': 'black', 'linewidth': 0.6})
ax.annotate(f'final: {correct[-1]}', (384, correct[-1]), xytext=(330, 418),
            fontsize=10, arrowprops={'arrowstyle': '-', 'color': 'black', 'linewidth': 0.6})
style(ax, [320, 340, 360, 380, 400, 420, 440, 460])
ax.set_ylabel(f'Held-out correct (of {DATA["heldout_total"]})')
ax.legend(loc='lower right', frameon=False)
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
