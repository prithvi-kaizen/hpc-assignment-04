#!/usr/bin/env python3
import argparse
import csv
from itertools import product
from math import isclose, isfinite
from pathlib import Path
from statistics import mean


THREADS = (32, 64, 128, 256)
BLOCKS = (1, 2, 4, 8, 16, 32, 64)
SHARES = tuple(range(0, 101, 10))
REPEATS = (1, 2, 3, 4, 5)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_table(path):
    lines = path.read_text().splitlines()
    require(all('FAILED' not in line for line in lines), f'{path}: found a verification failure')
    return [line.split() for line in lines if line and not line.startswith('#')]


def check_close(measured, expected, context, absolute=0.002, relative=0.002):
    require(isclose(measured, expected, abs_tol=absolute, rel_tol=relative),
            f'{context}: expected {expected}, found {measured}')


def check_series(root, series, configs, baseline, reference, hetero):
    path = root / f'{series}_runs.csv'
    with path.open(newline='') as handle:
        rows = list(csv.DictReader(handle))

    fields = ('cpu_pct', 'threads', 'blocks') if hetero else ('threads', 'blocks')
    expected_keys = {(*config, repeat) for config in configs for repeat in REPEATS}
    keys = set()
    grouped = {config: [] for config in configs}
    for row in rows:
        config = tuple(int(row[field]) for field in fields)
        key = (*config, int(row['run']))
        require(key in expected_keys and key not in keys, f'{path}: duplicate or unexpected run {key}')
        keys.add(key)
        require(row['verified'] == '1', f'{path}: sequential comparison failed for {key}')
        if reference is not None:
            require(int(row['result']) == reference, f'{path}: dot result differs for {key}')
        time_fields = ('total_ms', 'gpu_ms', 'cpu_ms') if hetero else ('total_ms', 'kernel_ms')
        elapsed = [float(row[field]) for field in time_fields]
        require(all(isfinite(value) and value >= 0 for value in elapsed) and elapsed[0] > 0,
                f'{path}: invalid times for {key}')
        if hetero:
            require(int(row['gpu_pct']) + config[0] == 100 and int(row['streams']) == 4
                    and int(row['omp_threads']) > 1, f'{path}: invalid compute split for {key}')
        grouped[config].append(elapsed)
    require(keys == expected_keys, f'{path}: {len(expected_keys - keys)} runs missing')

    table_path = root / f'{series}.dat'
    table = {}
    for row in read_table(table_path):
        config = tuple(map(int, row[:len(fields)]))
        require(config in grouped and config not in table, f'{table_path}: invalid configuration {config}')
        values = list(map(float, row[len(fields):]))
        average = list(map(mean, zip(*grouped[config])))
        total = average[0]
        if hetero:
            reported_total, speedup, gpu, cpu, sequential = values
            check_close(gpu, average[1], f'{table_path}: GPU average {config}')
            check_close(cpu, average[2], f'{table_path}: CPU average {config}')
        else:
            kernel, reported_total, kernel_speedup, speedup, sequential = values
            check_close(kernel, average[1], f'{table_path}: kernel average {config}')
            check_close(kernel_speedup, baseline / kernel, f'{table_path}: kernel speedup {config}')
        check_close(reported_total, total, f'{table_path}: total average {config}')
        check_close(sequential, baseline, f'{table_path}: sequential average {config}')
        check_close(speedup, baseline / reported_total, f'{table_path}: end-to-end speedup {config}')
        table[config] = reported_total
    require(set(table) == set(configs), f'{table_path}: average table is incomplete')
    return table, len(rows)


def validate(root, workload):
    dot = workload == 'dot'
    suffix = 'N1000000000' if dot else f'n{workload}'
    kind = 'dot' if dot else 'matpow'
    sequential_path = root / f'seq_{kind}_{suffix}.txt'
    lines = sequential_path.read_text().splitlines()
    summary = next(line.split() for line in lines if line.startswith('# avg_ms '))
    baseline = float(summary[2])
    reference = int(summary[4]) if dot else None
    sequential_rows = read_table(sequential_path)
    require(tuple(int(row[0]) for row in sequential_rows) == REPEATS, f'{sequential_path}: runs missing')
    times = [float(row[1]) for row in sequential_rows]
    require(all(isfinite(value) and value > 0 for value in times), f'{sequential_path}: invalid times')
    check_close(baseline, mean(times), f'{sequential_path}: sequential average')

    grid = tuple(product(THREADS, BLOCKS))
    _, gpu_count = check_series(root, f'{kind}_gpu_{suffix}', grid, baseline, reference, False)
    split, split_count = check_series(root, f'{kind}_hetero_{suffix}_split',
                                     tuple((share, 256, 64) for share in SHARES), baseline, reference, True)
    best_share = min(sorted(split), key=split.get)[0]
    _, hybrid_count = check_series(root, f'{kind}_hetero_{suffix}_tb',
                                   tuple((best_share, t, b) for t, b in grid), baseline, reference, True)
    print(f'{workload}: {len(REPEATS)} sequential runs, {gpu_count} GPU runs, '
          f'{split_count} split runs, {hybrid_count} hybrid grid runs. '
          f'All {gpu_count + split_count + hybrid_count} parallel runs verified. '
          f'Fastest measured split at 256 threads and 64 blocks: {best_share}% CPU.')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('results', type=Path)
    parser.add_argument('workloads', nargs='+', choices=('dot', '4096', '8192'))
    args = parser.parse_args()
    for workload in args.workloads:
        validate(args.results, workload)


if __name__ == '__main__':
    main()
