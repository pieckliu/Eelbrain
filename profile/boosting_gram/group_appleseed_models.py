"""Group comparison of the Appleseed models fit by appleseed_optimized_gram.py

usage: python group_appleseed_models.py RESULTS_ROOT [--out DIR] [--subjects 01 02 ...] [--samples N] [--no-plots]

RESULTS_ROOT contains ``sub-XX/MODEL/trf_result.pickle``. Each participant's source space is a scaled fsaverage, so
the maps are morphed to fsaverage (a relabeling) and pooled. For each M4 model:

- Vertex-wise test of the held-out proportion of variance explained, M4 model > baseline: one-tailed related
  t-test with threshold-free cluster enhancement (TFCE) and sign-flip permutations (all 2^n for n <= 13
  participants with the default number of samples), family-wise error corrected over the 3801 vertices.
- Test of the improvement averaged over all vertices (one value per participant, one-tailed related t-test).

The three M4 layers are also compared with each other on the averaged improvement (two-tailed related t-tests).

Writes ``group.json``, ``participants.csv`` (one row per participant and model), and maps (``*.png``):
mean proportion explained per model, mean improvement over baseline, and the TFCE t-map masked at p < .05.
"""
import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
from scipy import stats

from appleseed_optimized_gram import MODELS

BASELINE_NAME = 'baseline'
M4_NAMES = [name for name in MODELS if name != BASELINE_NAME]


def load_maps(
        root: Path,
        subjects: list[str],
) -> dict:
    "``{(subject, model): {'r': NDVar, 'proportion_explained': NDVar}}`` on fsaverage"
    from eelbrain import load, morph_source_space

    maps = {}
    for subject in subjects:
        for model in MODELS:
            result = load.unpickle(root / f'sub-{subject}' / model / 'trf_result.pickle')
            maps[subject, model] = {key: morph_source_space(result[key], 'fsaverage') for key in ('r', 'proportion_explained')}
    return maps


def labels_summary(
        mask,
) -> dict:
    "Number of vertices in ``mask`` (boolean NDVar) for each label of its parcellation"
    source = mask.source
    counts = {}
    for label in source.parc.cells:
        n = int(mask.x[source.parc == label].sum())
        if n:
            counts[label] = n
    return dict(sorted(counts.items(), key=lambda item: -item[1]))


def plot_participant_deltas(
        rows: list[dict],
        path: Path,
) -> None:
    """Improvement over baseline of each M4 model (mean over vertices), one line per participant

    Parameters
    ----------
    rows
        Rows of ``participants.csv``.
    path
        Image file.
    """
    import matplotlib.pyplot as plt

    values = {(row['subject'], row['model']): float(row['proportion_explained_mean']) for row in rows}
    subjects = sorted({row['subject'] for row in rows})
    deltas = np.array([[values[subject, model] - values[subject, BASELINE_NAME] for model in M4_NAMES] for subject in subjects])
    figure, ax = plt.subplots(figsize=(5, 4))
    positions = np.arange(len(M4_NAMES))
    for subject, delta in zip(subjects, deltas):
        ax.plot(positions, delta, color='0.7', marker='o', markersize=3, linewidth=0.8)
    ax.errorbar(positions, deltas.mean(0), deltas.std(0, ddof=1) / np.sqrt(len(subjects)), color='k', marker='s', linewidth=2, capsize=4, label=f'mean ± SEM (n={len(subjects)})')
    ax.axhline(0, color='k', linewidth=0.5)
    ax.set_xticks(positions, [name.removeprefix('m4-') for name in M4_NAMES])
    ax.set_xlabel('M4 layer added to baseline')
    ax.set_ylabel('Δ proportion explained (mean over vertices)')
    ax.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('root', type=Path)
    parser.add_argument('--out', type=Path, help="default: ROOT/group")
    parser.add_argument('--subjects', nargs='+', help="participants (default: all with complete results)")
    parser.add_argument('--samples', type=int, default=10000)
    parser.add_argument('--no-plots', action='store_true')
    args = parser.parse_args()
    from eelbrain import Dataset, Factor, combine, testnd

    if args.subjects is None:
        args.subjects = sorted(path.name[4:] for path in args.root.glob('sub-*') if all((path / model / 'summary.json').exists() for model in MODELS))
    out = args.out or args.root / 'group'
    out.mkdir(parents=True, exist_ok=True)
    n = len(args.subjects)
    print(f"{n} participants: {args.subjects}", flush=True)
    maps = load_maps(args.root, args.subjects)

    rows = []
    for (subject, model), values in maps.items():
        rows.append({'subject': subject, 'model': model, 'r_mean': float(values['r'].mean()), 'proportion_explained_mean': float(values['proportion_explained'].mean())})
    with (out / 'participants.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def stack(model: str, key: str):
        return combine([maps[subject, model][key] for subject in args.subjects])

    def region_mean(model: str) -> np.ndarray:
        return np.array([maps[subject, model]['proportion_explained'].mean() for subject in args.subjects])

    report = {'participants': args.subjects, 'samples': args.samples, 'models': {}}
    images = {}
    baseline_pe = stack(BASELINE_NAME, 'proportion_explained')
    baseline_mean = region_mean(BASELINE_NAME)
    for model in MODELS:
        pe = stack(model, 'proportion_explained')
        r = stack(model, 'r')
        entry = {
            'proportion_explained_mean': float(pe.mean()),
            'proportion_explained_max_of_group_mean': float(pe.mean('case').max()),
            'r_mean': float(r.mean()),
            'r_max_of_group_mean': float(r.mean('case').max()),
        }
        images[f'{model}_proportion_explained.png'] = (pe.mean('case'), f"{model}: proportion explained, mean of {n}", False, None)
        if model != BASELINE_NAME:
            delta = pe - baseline_pe
            delta_mean = region_mean(model) - baseline_mean
            ds = Dataset({'subject': Factor(args.subjects * 2, random=True), 'model': Factor([model] * n + [BASELINE_NAME] * n), 'pe': combine([pe, baseline_pe])})
            res = testnd.TTestRelated('pe', 'model', model, BASELINE_NAME, match='subject', data=ds, tail=1, tfce=True, samples=args.samples)
            significant = res.p <= 0.05
            t_masked = res.masked_parameter_map(0.05)
            region_test = stats.ttest_1samp(delta_mean, 0, alternative='greater')
            entry['vs_baseline'] = {
                'delta_proportion_explained_mean': float(delta.mean()),
                'delta_proportion_explained_max_of_group_mean': float(delta.mean('case').max()),
                'relative_increase_of_mean': float(delta_mean.mean() / baseline_mean.mean()),
                'region_mean_test': {'t': float(region_test.statistic), 'p_one_tailed': float(region_test.pvalue), 'n_participants_improved': int(np.sum(delta_mean > 0))},
                'tfce': {
                    'n_permutations': int(res.samples),
                    'p_min': float(res.p.min()),
                    't_max': float(res.t.max()),
                    'n_significant_vertices': int(significant.sum()),
                    'n_significant_lh': int(significant.sub(source='lh').sum()),
                    'n_significant_rh': int(significant.sub(source='rh').sum()),
                    'significant_vertices_by_label': labels_summary(significant),
                },
            }
            print(f"{model}: {json.dumps(entry['vs_baseline'])}", flush=True)
            images[f'{model}_delta_proportion_explained.png'] = (delta.mean('case'), f"{model} - baseline: proportion explained, mean of {n}", True, None)
            if significant.any():
                images[f'{model}_tfce_t_p05.png'] = (t_masked, f"{model} > baseline: t (TFCE, p < .05)", False, float(res.t.max()))
        report['models'][model] = entry

    # M4 layers compared with each other (improvement averaged over vertices)
    report['m4_layer_comparisons'] = {}
    for model_a, model_b in itertools.combinations(M4_NAMES, 2):
        test = stats.ttest_rel(region_mean(model_a), region_mean(model_b))
        report['m4_layer_comparisons'][f'{model_a} vs {model_b}'] = {'mean_difference': float(np.mean(region_mean(model_a) - region_mean(model_b))), 't': float(test.statistic), 'p_two_tailed': float(test.pvalue)}
    (out / 'group.json').write_text(json.dumps(report, indent=2))
    plot_participant_deltas(rows, out / 'delta_by_participant.png')
    print(json.dumps(report['m4_layer_comparisons'], indent=2), flush=True)

    if not args.no_plots:
        import mne
        from plot_appleseed_result import plot_map

        mne.viz.set_3d_backend('pyvistaqt')
        pe_vmax = max(float(np.percentile(image[0].x, 99)) for name, image in images.items() if name.endswith('_proportion_explained.png') and 'delta' not in name)
        delta_vmax = max([float(np.percentile(np.abs(image[0].x), 99)) for name, image in images.items() if 'delta' in name] or [None])
        for name, (ndvar, title, signed, vmax) in images.items():
            if vmax is None:
                if 'delta' in name:
                    vmax = delta_vmax
                else:
                    vmax = pe_vmax
            plot_map(ndvar, out / name, title, signed, vmax)


if __name__ == '__main__':
    main()
