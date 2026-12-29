"""Flatten a completed standalone benchmark and check the published medians."""
import csv
import json
from pathlib import Path
from statistics import median
import sys


def summarize(source):
    report = json.loads(source.read_text(encoding='utf-8'))
    opts = report['settings']
    if not report['complete'] or len(report['cases']) != len(opts['sizes']):
        raise ValueError('Incomplete measurements')
    for case in report['cases']:
        base = case['variants'][opts['mode']]
        for variant, row in case['variants'].items():
            times = row['times_ms']
            if (len(times) != opts['repeat'] or min(times) <= 0
                    or median(times) != row['median_ms']):
                raise ValueError(f'Inconsistent measurements for {variant}')
            fields = dict(atoms=case['atoms'], directed_edges=case['edges'],
                          directed_angles=case['angles'], variant=variant,
                          median_ms=round(row['median_ms'], 4), p90_ms=round(row['p90_ms'], 4),
                          atoms_per_s=round(row['atoms_per_s'], 1),
                          latency_ratio=round(row['median_ms'] / base['median_ms'], 4))
            if opts.get('phase_repeat'):
                for phase in ('forward', 'backward'):
                    samples = row[f'{phase}_times_ms']
                    if (len(samples) != opts['phase_repeat'] or min(samples) <= 0
                            or median(samples) != row[f'{phase}_median_ms']):
                        raise ValueError(f'Invalid {phase} measurements for {variant}')
                    fields[f'{phase}_median_ms'] = round(median(samples), 4)
                stream = case['variants'].get('stream')
                if stream:
                    fields['speedup_vs_stream'] = round(stream['median_ms'] / row['median_ms'], 4)
                    for phase in ('forward', 'backward'):
                        key = f'{phase}_median_ms'
                        fields[f'{phase}_saving_vs_stream_pct'] = round(
                            100 * (1 - row[key] / stream[key]), 2)
            if 'peak_allocated_bytes' in row:
                fields.update(peak_allocated_GiB=round(row['peak_allocated_bytes'] / 2**30, 4),
                              peak_extra_GiB=round(row['peak_extra_bytes'] / 2**30, 4),
                              peak_saving_pct=round(100 * (1 - row['peak_allocated_bytes'] /
                                                          base['peak_allocated_bytes']), 2))
            if 'first_dynamo' in row:
                eager = case['variants'].get(variant.removesuffix('_compile'))
                fields.update(
                    first_call_ms=round(row['first_call_ms'], 3),
                    first_new_graphs=row['first_dynamo']['unique_graphs'],
                    timed_new_graphs=row['timed_dynamo']['unique_graphs'],
                    timed_graph_breaks=row['timed_dynamo']['graph_break'],
                    speedup_vs_eager=(round(eager['median_ms'] / row['median_ms'], 4)
                                      if eager and variant.endswith('_compile') else ''),
                    peak_extra_saving_pct=round(100 * (1 - row['peak_extra_bytes'] /
                                                       base['peak_extra_bytes']), 2))
            fields.update({'max_abs_' + name: v for name, v in row['max_abs'].items()})
            fields['passed'] = row['passed']
            yield fields


if __name__ == '__main__':
    path = Path(sys.argv[1])
    rows = list(summarize(path))
    dest = path.with_suffix('.csv')
    with dest.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(f'{len(rows)} rows in {dest}')
    if not all(r['passed'] for r in rows):
        sys.exit(1)
