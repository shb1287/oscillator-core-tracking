"""Reproduce the analyses and figures for Tracking oscillator identities."""
from pathlib import Path
import argparse
import importlib.metadata
import json
import platform
import time

from src import adaptive, scn, scn_intervals, scn_phase_control, scn_distance
from src.verify import verify_results


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=root / 'results')
    parser.add_argument('--scn-archive', type=Path,
                        help='Original Abel et al. ZIP with fluorescence and cell coordinates')
    parser.add_argument('--baseline-only', action='store_true', help='Skip the Appendix B KDE grid')
    args = parser.parse_args()
    if args.scn_archive and not args.scn_archive.is_file():
        parser.error('--scn-archive must point to the downloaded ZIP file')
    out = args.output.resolve()
    out.mkdir(exist_ok=True, parents=True)
    figures = out / 'figures'
    figures.mkdir(exist_ok=True)
    started = time.perf_counter()
    report = {
        'software_version': json.loads((root / 'release.json').read_text(encoding='utf-8'))['version'],
        'python': platform.python_version(),
        'dependencies': {name: importlib.metadata.version(name) for name in ('numpy', 'scipy', 'matplotlib')},
    }
    if args.scn_archive:
        import prepare_scn
        report['raw_scn_preprocessing'] = prepare_scn.run(args.scn_archive, out / 'scn_preprocessing')
    report['adaptive'] = adaptive.run(out)
    report['scn'] = scn.run(out / 'scn', sensitivity=not args.baseline_only)
    report['scn_baseline_and_appendix_b'] = verify_results(out, sensitivity=not args.baseline_only)
    report['table_2'] = scn_intervals.run(out / 'scn')
    report['scn_supplement'] = scn_phase_control.run(out / 'scn_phase_control', out / 'scn')

    from src import adaptive_figures, manuscript_figures, scn_history_figure
    manuscript_figures.render(out)
    adaptive_figures.render_all(out)
    scn_history_figure.render(out / 'scn', figures / 'figure5.pdf')
    report['figure_6'] = scn_distance.run(figures, args.scn_archive, out / 'scn' if args.scn_archive else None)
    report['figures'] = [f'figure{suffix}.pdf' for suffix in ('1', '2', '3', '4', '5', '6', 'C1')]
    for name in report['figures']:
        if not (figures / name).is_file():
            raise FileNotFoundError(figures / name)
    report['elapsed_seconds'] = round(time.perf_counter() - started, 2)
    (out / 'verification.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print('Reproduction completed. Verification record:', out / 'verification.json')


if __name__ == '__main__':
    main()
