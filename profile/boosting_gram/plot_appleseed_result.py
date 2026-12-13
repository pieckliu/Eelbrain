"""Plot the held-out fit of appleseed_optimized_gram.py on the cortical surface

usage: python plot_appleseed_result.py RESULT_DIR

Writes ``r.png`` (held-out Pearson r) and ``proportion_explained.png`` into RESULT_DIR (lateral and medial
views of both hemispheres, inflated surface). Uses MNE's PyVista backend, because the mayavi/PySurfer screenshots
of ``eelbrain.plot.brain`` come out empty in this environment.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np
from eelbrain import NDVar, load


def plot_map(
        ndvar: NDVar,
        path: Path,
        title: str,
        signed: bool = False,
        vmax: float | None = None,
) -> None:
    """Plot a source-space map and save it

    Parameters
    ----------
    ndvar
        Values with a source dimension.
    path
        Image file.
    title
        Figure title.
    signed
        Plot positive and negative values with a diverging colormap (for differences).
    vmax
        Upper end of the color scale (default: 99th percentile of the absolute values).
    """
    source = ndvar.source
    stc = mne.SourceEstimate(ndvar.x[:, np.newaxis], source.vertices, 0, 1, source.subject)
    if vmax is None:
        vmax = float(np.percentile(np.abs(ndvar.x), 99))
    if signed:
        vmin = -vmax
        cmap = 'RdBu_r'
        clim = {'kind': 'value', 'pos_lims': [0, vmax / 2, vmax]}
    else:
        vmin = 0
        cmap = 'hot'
        clim = {'kind': 'value', 'lims': [0, vmax / 2, vmax]}
    panels = []
    for hemi in ('lh', 'rh'):
        brain = stc.plot(source.subject, surface='inflated', hemi=hemi, views=['lateral', 'medial'], view_layout='horizontal', subjects_dir=source.subjects_dir, colormap=cmap, clim=clim, transparent=not signed, smoothing_steps=5, colorbar=False, time_viewer=False, background='white', size=(1000, 400), cortex='low_contrast', show_traces=False, time_label=None)
        panels.append(brain.screenshot())
        brain.close()
    figure, axes = plt.subplots(2, 1, figsize=(10, 8.6), gridspec_kw={'height_ratios': [1, 1]})
    for ax, image, hemi in zip(axes, panels, ('Left hemisphere', 'Right hemisphere')):
        ax.imshow(image)
        ax.set_title(hemi)
        ax.set_axis_off()
    mappable = plt.cm.ScalarMappable(plt.Normalize(vmin, vmax), cmap)
    figure.colorbar(mappable, ax=axes, orientation='horizontal', fraction=0.04, pad=0.02, label=title)
    figure.suptitle(f"{title}\n(range {ndvar.x.min():.3g} to {ndvar.x.max():.3g}, color scale clipped at {vmax:.3g})")
    figure.savefig(path, dpi=120)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('result', type=Path)
    args = parser.parse_args()
    mne.viz.set_3d_backend('pyvistaqt')
    result = load.unpickle(args.result / 'trf_result.pickle')
    plot_map(result['r'], args.result / 'r.png', "Held-out Pearson r")
    plot_map(result['proportion_explained'], args.result / 'proportion_explained.png', "Proportion of variance explained")


if __name__ == '__main__':
    main()
