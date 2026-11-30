# SPDX-License-Identifier: MPL-2.0
"""Render the output CSV of anima_motion_bands for the tutorial."""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
source, output = map(Path, sys.argv[1:3])
data = np.genfromtxt(source, delimiter=',', names=True)
plt.rcParams.update({'font.size': 15, 'font.family': 'DejaVu Sans'})
fig, ax = plt.subplots(figsize=(12, 4.7), constrained_layout=True)
ax.plot(data['time'], data['input'], color='#8996a4', linewidth=1.7, label='Input')
ax.plot(data['time'], data['edited'], color='#355f88', linewidth=2.4, label='Two fine bands removed')
ax.plot(data['time'], data['coarse'], color='#385b50', linewidth=1.5, linestyle='--', label='Coarse level')
ax.set(xlabel='Time (s)', ylabel='Elbow angle (rad)', xlim=(0, data['time'][-1]))
ax.spines[['top', 'right']].set_visible(False)
ax.grid(axis='y', alpha=.15)
ax.legend(frameon=False, loc='upper center', ncol=3, bbox_to_anchor=(.5, 1.18))
fig.savefig(output, dpi=160, facecolor='white')
