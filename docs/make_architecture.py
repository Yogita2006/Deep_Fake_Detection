"""Draws docs/architecture.png."""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
fig, ax = plt.subplots(figsize=(13, 7.2)); ax.set_xlim(0, 13); ax.set_ylim(0, 7.2); ax.axis('off')


def box(x, y, w, h, text, fc, fs=9.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.04,rounding_size=0.12', fc=fc, ec='#333', lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, fontweight='bold' if bold else 'normal')


def arrow(x1, y1, x2, y2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='->', lw=1.3, color='#444'))


box(0.2, 3.1, 1.7, 1.0, 'Upload\n(image / video)', '#e5e7eb', bold=True)
box(2.3, 5.4, 2.6, 1.2, 'Full image\nResize 380x380\nImageNet normalise', '#ede9fe')
box(2.3, 3.0, 2.6, 1.2, 'Face-aware branch\nres10 SSD / Haar\ncrop with context', '#dbeafe')
box(5.3, 5.4, 3.0, 1.2, 'ORIGINAL ENSEMBLE (unchanged)\n7 x EfficientNet-B7 (DFDC)\nmean logit -> sigmoid', '#c4b5fd')
box(5.3, 3.7, 3.0, 1.0, 'Frozen B7 #1 features\n2,560 values -> logistic head', '#bfdbfe')
box(5.3, 2.3, 3.0, 1.0, 'Texture features (3,017)\nresidual co-occurrence +\nspectra -> logistic head', '#bfdbfe')
box(8.7, 2.9, 2.0, 1.4, 'Fusion (LR on\nout-of-fold logits)\n+ Platt calibration\n= GAN-face specialist', '#93c5fd')
box(8.7, 5.4, 2.0, 1.2, 'Face-swap\nspecialist\nP_legacy', '#c4b5fd')
box(11.0, 3.9, 1.85, 1.6, 'Decision\nFake if\nP_gan > 0.5 OR\nP_legacy > 0.5\nP = max', '#fde68a', bold=True)
box(11.0, 1.2, 1.85, 1.9, 'Response\nlabel, P, branch\nscores, warnings,\ncharts, heatmaps,\nreport (Gemini\nor fallback)', '#e5e7eb')
box(0.2, 0.5, 10.5, 1.0, 'Legacy mode (selectable): the original 7-model pipeline, 0.5 threshold, every-30th-frame video sampling,\n'
    'original Gemini prompt and score parser (its random fallback is labelled in the response)', '#f3f4f6', fs=9)
arrow(1.9, 3.6, 2.3, 6.0); arrow(1.9, 3.6, 2.3, 3.6)
arrow(4.9, 6.0, 5.3, 6.0); arrow(4.9, 3.6, 5.3, 4.2); arrow(4.9, 3.6, 5.3, 2.8)
arrow(8.3, 4.2, 8.7, 3.8); arrow(8.3, 2.8, 8.7, 3.4); arrow(8.3, 6.0, 8.7, 6.0)
arrow(10.7, 6.0, 11.4, 5.5); arrow(10.7, 3.6, 11.0, 4.3); arrow(11.9, 3.9, 11.9, 3.1)
ax.text(6.8, 4.95, 'B7 #1 runs once on the full image; again on the face crop only when a crop is used',
        ha='center', fontsize=7.5, style='italic')
ax.set_title('DeepGuard 2.0 architecture (enhanced mode)', fontsize=14, fontweight='bold')
fig.savefig(os.path.join(HERE, 'architecture.png'), dpi=130, bbox_inches='tight')
