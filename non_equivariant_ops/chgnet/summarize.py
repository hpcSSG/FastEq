"""Verify recorded samples, then export per-variant latency and allocation data."""
import argparse
import csv
import json
from math import ceil
from pathlib import Path
from statistics import median


def rows(path):
    data = json.loads(path.read_text())
    opts = data['settings']
    assert data['complete'] and data['passed'] and data['environment']['weights_equal']
    assert [v['scale'] for v in data['cases']] == opts['sizes']
    for case in data['cases']:
        # Public records preserve the outcome of the per-process check.
        for when in ('start', 'end'):
            if 'sole_gpu_client_' + when in case:
                assert case['sole_gpu_client_' + when] is True
            else:
                observed = [int(s.split(',')[0]) for s in case['clients_' + when]]
                assert observed == [data['environment']['pid']]
        variants = case['variants']
        assert list(variants) == opts['variants']
        base = variants['fast03']
        for name,v in variants.items():
            t = v['times_ms']
            assert len(t) == opts['repeat'] and median(t)==v['median_ms'] and min(t)>0
            assert v['p90_ms']==sorted(t)[ceil(len(t)*.9)-1] and v['passed']
            for key in ('to_energy_ms','after_energy_ms'):
                assert len(v[key]) == opts['phase_repeat'] and min(v[key])>0
            yield dict(file=path.name,elements='+'.join(opts['elements']),
                       atoms=case['atoms'],edges=case['edges'],angles=case['angles'],
                       tile=opts['tile'],variant=name,comparison=v['compared_to'],
                       median_ms=round(median(t),5),p90_ms=round(v['p90_ms'],5),
                       to_energy_ms=round(median(v['to_energy_ms']),5),
                       after_energy_ms=round(median(v['after_energy_ms']),5),
                       peak_GiB=round(v['peak_bytes']/2**30,5),
                       extra_GiB=round(v['extra_bytes']/2**30,5),
                       atoms_per_sec=round(v['atoms_per_s'],1),
                       speedup_vs_fast03=round(base['median_ms']/median(t),4),
                       peak_saving_vs_fast03_pct=round(100*(1-v['peak_bytes']/base['peak_bytes']),3),
                       **{'max_abs_'+k:e for k,e in v['max_abs'].items()},passed=v['passed'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', type=Path, nargs='*')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    folder = Path(__file__).resolve().parent / 'results'
    inputs = args.inputs or [folder / n for n in (
        'chgnet.json', 'extra.json', 'tile_131072.json', 'tile_262144.json', 'Si.json', 'Cu.json')]
    results = [r for path in inputs for r in rows(path)]
    target = args.output or (inputs[0].parent / 'results.csv')
    with target.open('w', newline='', encoding='utf-8') as out:
        writer = csv.DictWriter(out, fieldnames=list(results[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(results)
    print(f"Verified {len(results)} configurations in {target}")
