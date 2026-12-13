"""Compare two fits of appleseed_optimized_gram.py vertex by vertex

usage: python compare_appleseed_models.py FULL_DIR BASELINE_DIR OUT_DIR

Writes ``comparison.json`` (summary), ``comparison_vertices.csv`` and maps of the differences in held-out
Pearson r and in the proportion of variance explained (full minus baseline) into OUT_DIR.
"""
import argparse
import csv
import json
from pathlib import Path

import mne
import numpy as np
from eelbrain import NDVar, load

from plot_appleseed_result import plot_map


def describe(difference: np.ndarray) -> dict:
    "Summary statistics of a vertex-wise difference"
    return {
        'mean': float(difference.mean()),
        'median': float(np.median(difference)),
        'min': float(difference.min()),
        'max': float(difference.max()),
        'p95': float(np.percentile(difference, 95)),
        'n_positive': int(np.sum(difference > 0)),
        'n_negative': int(np.sum(difference < 0)),
        'n_zero': int(np.sum(difference == 0)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('full', type=Path)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    full = load.unpickle(args.full / 'trf_result.pickle')
    baseline = load.unpickle(args.baseline / 'trf_result.pickle')
    source = full['r'].source
    if baseline['r'].source != source:
        raise ValueError("The two fits have different source spaces")

    r_full, r_baseline = full['r'].x, baseline['r'].x
    pe_full, pe_baseline = full['proportion_explained'].x, baseline['proportion_explained'].x
    delta_r = r_full - r_baseline
    delta_pe = pe_full - pe_baseline
    hemispheres = np.where(np.arange(len(source)) < source.lh_n, 'lh', 'rh')
    vertices = np.concatenate(source.vertices)
    # vertices where the baseline model fits well (top 10 % by baseline r)
    well_fit = r_baseline >= np.percentile(r_baseline, 90)

    summary = {
        'full': json.loads((args.full / 'summary.json').read_text())['model'],
        'baseline': json.loads((args.baseline / 'summary.json').read_text())['model'],
        'n_vertices': len(source),
        'r_full_mean': float(r_full.mean()),
        'r_baseline_mean': float(r_baseline.mean()),
        'delta_r': describe(delta_r),
        'delta_proportion_explained': describe(delta_pe),
        'top10pct_baseline_vertices': {
            'n': int(well_fit.sum()),
            'delta_r': describe(delta_r[well_fit]),
            'delta_proportion_explained': describe(delta_pe[well_fit]),
            'relative_increase_proportion_explained': float(delta_pe[well_fit].sum() / pe_baseline[well_fit].sum()),
        },
        'by_hemisphere': {hemi: {'delta_r_mean': float(delta_r[hemispheres == hemi].mean()), 'delta_proportion_explained_mean': float(delta_pe[hemispheres == hemi].mean())} for hemi in ('lh', 'rh')},
        'top_vertices_delta_proportion_explained': [
            {'hemisphere': hemispheres[i], 'vertex': int(vertices[i]), 'delta_proportion_explained': float(delta_pe[i]), 'delta_r': float(delta_r[i]), 'r_full': float(r_full[i])}
            for i in np.argsort(delta_pe)[::-1][:10]
        ],
    }
    (args.out / 'comparison.json').write_text(json.dumps(summary, indent=2))
    with (args.out / 'comparison_vertices.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['target_index', 'hemisphere', 'vertex', 'r_full', 'r_baseline', 'delta_r', 'pe_full', 'pe_baseline', 'delta_pe'])
        for i in range(len(source)):
            writer.writerow([i, hemispheres[i], vertices[i], r_full[i], r_baseline[i], delta_r[i], pe_full[i], pe_baseline[i], delta_pe[i]])

    mne.viz.set_3d_backend('pyvistaqt')
    plot_map(NDVar(delta_r, source, 'delta_r'), args.out / 'delta_r.png', "Δ held-out r (baseline + M4 − baseline)", signed=True)
    plot_map(NDVar(delta_pe, source, 'delta_pe'), args.out / 'delta_proportion_explained.png', "Δ proportion explained (baseline + M4 − baseline)", signed=True)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
