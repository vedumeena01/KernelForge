"""Recompute the published T4 comparisons and cross-check archived profiler exports.

Uses only Python 3.10+ and the bundled files. This script does not launch CUDA.
"""
import csv
import hashlib
import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'qa'))
from verify_results import validate

DATA = ROOT / 'evidence' / 't4'
B, P = DATA / 'benchmark', DATA / 'profile'
SOURCE = 'e673af7d480c25bf5c6faba1c6b6cfa05da5b74be88fd9e70e5d8325d4bb5be0'
CONFLICT = 'l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum'
INST = 'smsp__inst_executed.sum'
PUBLIC = {('reduce', 'basic'): 3, ('reduce', 'warp'): 3, ('vector', 'unfused'): 2,
          ('vector', 'fused'): 1, ('transpose', 'naive'): 1, ('transpose', 'tiled'): 1,
          ('transpose', 'padded'): 1}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def doc(path):
    return json.loads(path.read_text(encoding='utf-8'))


def rows(path):
    with path.open(encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle))


def validate_benchmarks():
    for path in (B, P):
        status = doc(path / 'status.json')
        require(status['source_sha256'] == SOURCE, f'Unexpected source in {path}')
        require(all(s['exit'] == 0 for s in status['steps']) and
                set(status['stages'].values()) == {'passed'}, f'Stage failure in {path}')
    check = doc(B / 'check-cuda.json')
    require(check['backend'] == 'cuda' and not check['fixture'] and check['verdict'] == 'PASS'
            and check['passed'] == len(check['results']) == 245 and len(check['coverage']) == 13
            and all(r['status'] == 'passed' for r in check['results']), 'CUDA checks incomplete')
    require(Counter(r['kind'] for r in check['results']) ==
            {'positive': 186, 'negative': 56, 'behaviour': 3}, 'Unexpected coverage')
    order, timings, ids = {}, {}, set()
    for run, folder, expected in [('smoke', B/'results/smoke-cuda', 52),
                                  ('forward', B/'results/full-cuda', 156),
                                  ('reverse', B/'results/full-cuda-reverse', 156),
                                  ('profile smoke', P/'smoke', 52)]:
        report = validate(folder)
        require(not report.errors and not report.warnings and report.measured == expected,
                f'{run} validation failed: {report.errors} {report.warnings}')
        hw = report.hardware
        require(hw['backend'] == 'cuda' and hw['device'] == 'Tesla T4' and hw['seed'] == 1234
                and hw['run_id'] not in ids, run)
        ids.add(hw['run_id'])
        if run not in ('forward', 'reverse'):
            continue
        require(hw['case_order'] == run, run)
        series = doc(folder / 'samples.json')
        timings[run], order[run] = {}, []
        for i, row in enumerate(doc(folder / 'benchmarks.json')['rows']):
            require(row['warmup'] == 5 and row['iterations'] == 30 and row['dtype'] == 'fp32', run)
            key = (row['op'], row['shape'], row['variant'], row['scope'])
            timings[run][key] = statistics.median(series[str(i)]) * 1000
            if row['scope'] == 'kernel':
                order[run].append(key)
    require(order['forward'] == order['reverse'][::-1] and len(order['forward']) == 39, 'Case order')
    return check['coverage'], timings


def sanitizer(folder, job):
    tool = job['tool']
    log = (folder/'output.txt').read_text(encoding='utf-8')
    require('4 successful rows' in log and 'COMPUTE-SANITIZER' in log, folder)
    if tool == 'racecheck':
        expected = 'RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)'
    else:
        expected = 'ERROR SUMMARY: 0 errors'
    require(expected in log and not re.search(r'SUMMARY: [1-9]', log), folder)
    if tool == 'memcheck':
        require('LEAK SUMMARY: 0 bytes leaked in 0 allocations' in log, folder)


def ncu(folder, launches):
    data = rows(folder/'details.csv')
    require({r['ID'] for r in data} == set(map(str, range(launches))), folder)
    result = {}
    for key in (CONFLICT, INST):
        entries = [r for r in data if r['Metric Name'] == key]
        require(len(entries) == launches and {r['ID'] for r in entries} ==
                set(map(str, range(launches))), folder)
        result[key] = [int(r['Metric Value'].replace(',', ''))
                       for r in sorted(entries, key=lambda r: int(r['ID']))]
    return result


def nsys(folder, launches):
    trace = rows(folder/'stats_cuda_gpu_trace.csv')
    require({r['Device'] for r in trace} == {'Tesla T4 (0)'}, folder)
    counts, durations = Counter(), Counter()
    for r in trace:
        counts[r['Name']] += 1
        durations[r['Name']] += int(r['Duration (ns)'])
    kernels = rows(folder / 'stats_cuda_gpu_kern_sum.csv')
    memory = rows(folder / 'stats_cuda_gpu_mem_time_sum.csv')
    require(sum(int(r['Instances']) for r in kernels) == 10 * launches, folder)
    for r in kernels + memory:
        name = r.get('Name') or r['Operation']
        require(counts.pop(name) == int(r.get('Instances') or r['Count'])
                and durations[name] == int(r['Total Time (ns)']), (folder, name))
    require(not counts, folder)
    return durations['[CUDA memcpy Host-to-Device]'] / sum(durations.values())


def validate_profiles(coverage):
    summary = doc(P/'profile_summary.json')
    require(summary['device'] == 'Tesla T4' and summary['instrumented'] and
            summary['planned'] == 66 and summary['tool_status'] == {'passed': 66}
            and len(summary['ncu_exports']) == 7 and
            all(x['status'] == 'exported' for x in summary['ncu_exports']), 'Tool status')
    require(rows(P/'profile_summary.csv') == summary['runs'], 'CSV and JSON differ')
    prof, = P.glob('profiles-*')
    expected = {(tool, *name.split('/')) for name in coverage for tool in
                ('memcheck', 'racecheck', 'synccheck', 'initcheck')}
    expected.update((t, op, var) for op, var in PUBLIC for t in ('ncu','nsys'))
    logged = {(j['tool'], j['op'], j['variant']): j for j in summary['runs']}
    require(len(summary['runs']) == len(logged) == len(expected) == 66 and set(logged) == expected,
            'Missing or duplicate tool runs')
    metrics, fractions = {}, {}
    for file in sorted(prof.glob('*/summary.json')):
        for job in doc(file)['runs']:
            op, var, tool = job['op'], job['variant'], job['tool']
            match = logged.pop((tool, op, var))
            require(all(job[k] == v for k, v in match.items()) and job['status'] == 'passed', job)
            folder = file.parent / job['name']
            if tool in ('ncu', 'nsys'):
                require(job['shape'] == ('2049x2047' if op == 'transpose' else '4194304'), folder)
                target, fn = (metrics, ncu) if tool == 'ncu' else (fractions, nsys)
                target[op, var] = fn(folder, PUBLIC[op, var])
            else:
                require(job['shape'] == {'matmul': '33x17x65', 'transpose': '31x37',
                                         'reduce': '1003', 'vector': '1003'}[op], folder)
                sanitizer(folder, job)
    require(not logged, 'Missing raw logs')
    return metrics, fractions


def main():
    coverage, timings = validate_benchmarks()
    metrics, fractions = validate_profiles(coverage)
    print('Verified 245 archived checks, 364 benchmark rows and 52 separate smoke rows.')
    print('Cross-checked 52 sanitizer logs, 7 Nsight Compute exports and 7 Systems traces.')
    for op, shape, first, second in [('reduce','4194304','basic','warp'),
                                     ('vector','4194304','unfused','fused'),
                                     ('transpose','2049x2047','tiled','padded'),
                                     ('transpose','2049x2047','naive','padded')]:
        print(f'\n{op} {shape}, {first} to {second}')
        for run, data in timings.items():
            for scope in ('kernel','end_to_end'):
                a,b = (data[op, shape, v, scope] for v in (first, second))
                print(f'{run:7} {scope:10} {a:9.3f} -> {b:9.3f} us, {a/b:.4f}x, time change {b/a-1:+.2%}')
    print('Transpose shared-memory bank conflicts, tiled and padded:',
          *(metrics['transpose', v][CONFLICT][0] for v in ('tiled', 'padded')))
    a,b = (metrics['reduce', v][INST][0] for v in ('basic', 'warp'))
    print(f'Reduction first launch, executed instructions: {a:,} -> {b:,} ({b/a-1:+.2%})')
    print(f"Warp reduction, H2D share of summed GPU activity durations: {fractions['reduce','warp']:.2%}")
    for line in (DATA/'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
        expected, name = line.split('  ', 1)
        path = (DATA/name).resolve()
        require(path.is_relative_to(DATA.resolve()) and
                hashlib.sha256(path.read_bytes()).hexdigest() == expected, name)
    print('Evidence file hashes verified.')


if __name__ == '__main__':
    main()
