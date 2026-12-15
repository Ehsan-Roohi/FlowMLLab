#!/usr/bin/env python3
"""CPU/Kokkos step comparison. Execution evidence, never a training-data release."""
import argparse
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import shutil
import socket
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time

spec = importlib.util.spec_from_file_location('step_campaign', Path(__file__).with_name('campaign.py'))
campaign = importlib.util.module_from_spec(spec)
spec.loader.exec_module(campaign)
pilot = campaign.pilot
spec = importlib.util.spec_from_file_location('gpu_checkpoint', Path(__file__).with_name('gpu_checkpoint.py'))
checkpoint = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checkpoint)
POINTER = 'LATEST_SPARTA_STEP_GPU_BENCHMARK'
FILES = ['gpu_benchmark.py', 'gpu_job.sh', 'submit_gpu_benchmark.sh', 'cuda_probe.cu',
         'verify_gpu.py', 'GPU.md', 'campaign.py', 'pilot.py', 'gpu_checkpoint.py',
         'gpu_preempt.py', 'gpu_guard.sh', 'verify_gpu_resume.py']
ARCH = {'a40': ('8.6', 'AMPERE86'), 'a100': ('8.0', 'AMPERE80'), 'h100': ('9.0', 'HOPPER90')}


def load(path):
    return json.loads(Path(path).read_text())


def kk_deck(path):
    """Require accelerated implementations for particle/collision computes.

    ave/time and ave/surf remain host fixes at this source pin. Their synchronization
    costs belong in the measured time, not in an assumed speedup.
    """
    # At this pin the wall dispatch compares sc->style with "diffuse", so writing
    # diffuse/kk explicitly fails. -sf kk selects SurfCollideDiffuseKokkos while
    # retaining the canonical style name. Its kokkosable flag is checked upstream.
    mappings = {'collide': (1, {'vss'}),
                'compute': (2, {'boundary', 'grid', 'thermal/grid', 'surf'}),
                'fix': (2, {'emit/face', 'grid/check', 'ave/grid'})}
    result = []
    for line in Path(path).read_text().splitlines():
        fields = line.split()
        if fields and fields[0] in mappings:
            index, styles = mappings[fields[0]]
            if len(fields) > index and fields[index] in styles:
                fields[index] += '/kk'
                line = ' '.join(fields)
        result.append(line)
    Path(path).write_text('\n'.join(result) + '\n')


def command(binary, backend, launcher='mpirun', ranks=16, host_kokkos=False, serial=False):
    result = [] if serial else [launcher, '-np', str(1 if backend == 'kokkos' else ranks), '--bind-to', 'core']
    result += [str(binary)]
    if backend == 'kokkos':
        result += ['-k', 'on']
        if not host_kokkos:
            result += ['g', '1']
        result += ['-sf', 'kk']
        # The pinned SPARTA parser accepts yes/no, not on/off. Exercise this
        # same package option in the host regression as in the CUDA allocation.
        result += ['-pk', 'kokkos', 'gpu/aware', 'no']
    return result


def execute(path, cmd, timeout=7200, gpu_uuid=None):
    path = Path(path)
    monitor = None
    with open(path/'in.step') as inp, open(path/'solver.stdout', 'w') as output, \
         open(path/'gpu-memory.csv', 'w') as memory:
        if gpu_uuid:
            monitor = subprocess.Popen(['nvidia-smi', '-i', gpu_uuid,
                '--query-gpu=timestamp,memory.used,utilization.gpu',
                '--format=csv,noheader,nounits', '--loop-ms=500'],
                stdout=memory, stderr=subprocess.DEVNULL)
        start = time.monotonic()
        try:
            completed = subprocess.run(cmd, cwd=path, stdin=inp, stdout=output,
                                       stderr=subprocess.STDOUT, timeout=timeout)
        finally:
            if monitor:
                monitor.terminate()
                monitor.wait(timeout=10)
        elapsed = time.monotonic()-start
    log = (path/'solver.stdout').read_text(errors='replace')
    if completed.returncode:
        print(log[-10000:], file=sys.stderr)
        raise RuntimeError(f'Solver failed rc={completed.returncode}: {path}')
    stuck = [int(v) for v in re.findall(r'Particles stuck\s*=\s*(\d+)', log)]
    if re.search(r'^ERROR', log, re.M) or not stuck or any(stuck):
        raise ValueError(f'Solver error or stuck-particle accounting invalid: {path}')
    loops = re.findall(r'Loop time of ([\d.eE+-]+) on (\d+) procs for (\d+) steps with (\d+) particles', log)
    if not loops:
        raise ValueError('Solver timing lines absent')
    memory_samples = []
    for line in (path/'gpu-memory.csv').read_text().splitlines():
        values = line.split(',')
        if len(values) == 3:
            with contextlib.suppress(ValueError):
                memory_samples.append(float(values[1]))
    timing = dict(wall_seconds=elapsed,
                  loops=[dict(seconds=float(t), ranks=int(n), steps=int(s), end_particles=int(p))
                         for t, n, s, p in loops],
                  peak_device_memory_sampled_mib=max(memory_samples, default=None),
                  memory_note='500 ms samples of allocated device usage, not an exact allocation peak.',
                  command=cmd)
    pilot.write_json(path/'timing.json', timing)
    return timing


def smoke_row(height=50):
    row = campaign.matrix()[6].copy()
    row.update(id=f'gpu_smoke_h{height}', height_percent=height, nx=20, ny=100, ppc=8,
               warmup_steps=100, sampling_steps=400, block_steps=50, sample_every=10)
    return row


def validate_case(path):
    with contextlib.redirect_stdout(io.StringIO()):
        result = campaign.summarize_case(path)
    if result['stuck_particles'] != 0:
        raise ValueError('Stuck particles')
    return result


def resumable_case(root, row, restart, cmd, backend, gpu_uuid=None, timeout=7200):
    root = Path(root)
    done = checkpoint.completed(root)
    if done:
        print(f'REUSE_COMPLETED_ARM={root}', flush=True)
        return done
    attempts = root/'attempts'; attempts.mkdir(parents=True, exist_ok=True)
    # Never overwrite an interrupted output or append new samples to its averages.
    number = max([int(p.name) for p in attempts.iterdir() if p.name.isdigit()], default=0)+1
    path = attempts/f'{number:04d}'
    warm = checkpoint.latest_warm(root)
    resumed_row = row.copy()
    if warm:
        restart = warm
        # Collision maxima and RNG are not restored: re-equilibrate for one block,
        # then collect an entirely new, full-length sampling window.
        resumed_row['warmup_steps'] = row['block_steps']
        print(f'RESUME_PARTICLES={warm} NEW_SAMPLING_WINDOW=True', flush=True)
    campaign.generate_case(path, resumed_row, restart, 'smoke' if restart else None, smoke=True)
    metadata = load(path/'case.json')
    metadata.update(checkpoint_resume=bool(warm), attempt=number,
                    interrupted_prior_attempts=number-1, training_data_approved=False)
    pilot.write_json(path/'case.json', metadata)
    checkpoint.checkpoint_deck(path)
    if backend == 'kokkos': kk_deck(path/'in.step')
    timing = execute(path, cmd, timeout=timeout, gpu_uuid=gpu_uuid)
    if checkpoint.latest_warm(root) != path/'restart.warm':
        raise ValueError('Warm checkpoint commit missing after successful solver')
    expected = [resumed_row['warmup_steps'], row['sampling_steps']-row['block_steps'], row['block_steps']]
    if [x['steps'] for x in timing['loops']] != expected:
        raise ValueError(f'Unexpected benchmark loop segmentation: expected {expected}')
    timing.update(checkpoint_resumed=bool(warm), attempt=number,
        allocation=dict(job=os.environ.get('SLURM_JOB_ID'),
            restart_count=os.environ.get('SLURM_RESTART_COUNT', '0'),
            host=socket.gethostname(), gpu_uuid=gpu_uuid),
        warmup_loop_seconds=timing['loops'][0]['seconds'],
        sampling_loop_seconds=sum(v['seconds'] for v in timing['loops'][1:]),
        wall_note='Successful attempt only; interrupted attempts retained separately.')
    pilot.write_json(path/'timing.json', timing)
    report = validate_case(path)
    checkpoint.commit_result(root, path, timing, report)
    return path, timing, report


def preflight(out, cpu_binary, kk_binary, launcher='mpirun', host_kokkos=False, serial=False):
    root = Path(out)/'preflight'
    root.mkdir(exist_ok=True)
    fresh = {}
    launch = {b: command(cpu_binary if b == 'cpu' else kk_binary, b, launcher,
                        ranks=2, host_kokkos=host_kokkos, serial=serial) for b in ['cpu', 'kokkos']}
    for height in [16, 50, 75]:
        for backend in ['cpu', 'kokkos']:
            path = root/f'{backend}-fresh-h{height}'
            fresh[backend, height], _, _ = resumable_case(path, smoke_row(height), None,
                launch[backend], backend, timeout=300)
            print(f'GPU_ROUTE_FRESH_PASS backend={backend} height={height}', flush=True)
    # Both directions matter: existing CPU particles -> GPU, and GPU checkpoint -> CPU.
    for previous, backend in [('cpu', 'kokkos'), ('kokkos', 'cpu')]:
        path = root/f'{previous}-to-{backend}'
        resumable_case(path, smoke_row(), fresh[previous,50]/'restart.final',
                       launch[backend], backend, timeout=300)
        print(f'GPU_ROUTE_RESTART_PASS from={previous} to={backend}', flush=True)
    pilot.write_json(Path(out)/'preflight.json', dict(status='preflight_complete',
        kokkos_backend='Serial' if host_kokkos else 'CUDA',
        actual_cuda_test=not host_kokkos, training_data_approved=False))


def benchmark_row(seed):
    # Independent of the archived refinement matrix: a later matrix edit must
    # not silently turn this benchmark into a much larger simulation.
    return dict(id=f'gpu_benchmark_s{seed}', seed=seed, phase='gpu_benchmark',
                height_percent=50, nx=1000, ny=200, ppc=20, dt_s=campaign.COMMON_DT,
                warmup_steps=700, sampling_steps=1400, block_steps=350, sample_every=35)


def check_particle_budget(row):
    estimate = row['nx']*row['ny']*(1-.3*row['height_percent']/100)*row['ppc']*1.5
    if (row['nx']>1000 or row['ny']>200 or row['ppc']>20 or estimate>5100000.01):
        raise ValueError('PILOT_PARTICLE_BUDGET_EXCEEDED: no mesh/PPC enlargement is authorized')
    return round(estimate)


def run(out):
    out = Path(out).resolve()
    cfg = load(out/'manifest.json')
    hardware = load(out/'cuda-device.json')
    cpu, gpu = out/'build-cpu'/'src'/'spa_mpi', out/'build-gpu'/'src'/'spa_kokkos_cuda'
    launcher = cfg['mpi_launcher']
    preflight(out, cpu, gpu, launcher)
    restart = Path(cfg['restart'])
    # Hash once, then require exactly the same restart for every timed arm.
    restart_hash = pilot.sha(restart)
    if restart_hash != cfg['restart_sha256']:
        raise ValueError('Pilot restart changed since submission; refusing mixed provenance')
    summary = dict(status='benchmark_running', flowmllab_commit=cfg['flowmllab_commit'],
        sparta_commit=pilot.SPARTA_COMMIT, hardware=hardware, restart=str(restart),
        restart_sha256=restart_hash, measurements=[], comparisons=[], particle_policy='retain successful pilot grid and particle weight',
        grid=[1000,200], ppc_outlet_reference=20, initial_particles_estimate=5100000,
        training_data_approved=False, scientific_cpu_gpu_equivalence_validated=False,
        notes=['Three paired repeat runs begin at the same CPU pilot restart; they are not independent flow datasets.',
               'Seed labels do not imply identical CPU/GPU random trajectories.',
               'Cell sampling cadence and dt match campaign; benchmark block dumps occur 100x more often.',
               'Warmup loop timing measures pressure-driven transport/collisions before field tallies.',
               'Sampling loop timing includes all tallies and deliberately frequent compressed output.',
               'End-to-end timing includes input, MPI startup, restart read/write, checkpoint sealing and output.',
               'Completed arms survive preemption. Only uninterrupted same-allocation pairs enter speedups.',
               'Resumed particles receive one equilibration block and a fresh full sampling window; RNG is not restored.',
               'Short-window field differences are diagnostics, not a statistical equivalence test.',
               'No fine-grid or increased-PPC cases are generated. Open-boundary particle inventory can fluctuate physically.'])
    pilot.write_json(out/'gpu_benchmark_report.json', summary)
    for i, seed in enumerate(campaign.SEEDS):
        reports, timings, paths = {}, {}, {}
        # Alternate arm order to reduce warm-cache/order bias.
        for backend in (['cpu', 'kokkos'] if i % 2 == 0 else ['kokkos', 'cpu']):
            path = out/f'benchmark-{backend}-s{seed}'
            row = benchmark_row(seed)
            check_particle_budget(row)
            cmd = command(cpu if backend == 'cpu' else gpu, backend, launcher)
            path, timing, reports[backend] = resumable_case(path, row, restart, cmd,
                backend, gpu_uuid=hardware['uuid'] if backend == 'kokkos' else None)
            timing.update(backend=backend, seed=seed)
            summary['measurements'].append(timing)
            timings[backend], paths[backend] = timing, path
            pilot.write_json(out/'gpu_benchmark_report.json', summary)
            print(f'BENCHMARK_ARM_COMPLETE backend={backend} seed={seed} wall_s={timing["wall_seconds"]:.3f}', flush=True)
        # diagnostic_probes reads the verified raw cumulative dump and uses fixed physical bins.
        probes = {}
        for b, p in paths.items():
            probes[b] = {(r[0],r[1]):dict(zip(['x_m','y_m','area_m2','u_m_s','v_m_s','p_Pa'],r[2:]))
                         for r in campaign.diagnostic_probes(p/'grid.final.gz', load(p/'case.json'))}
        # field_difference uses its second argument as the reference norm.
        difference = campaign.field_difference(probes['kokkos'], probes['cpu'])
        # A resumed allocation can be a different node. Do not silently pool
        # cross-allocation CPU/GPU timings into a same-node speedup claim.
        keys = ['job', 'restart_count', 'host']
        comparable = (not any(t['checkpoint_resumed'] for t in timings.values()) and
            all(timings['cpu']['allocation'][k] == timings['kokkos']['allocation'][k] for k in keys))
        summary['comparisons'].append(dict(seed=seed, field_difference=difference,
            eligible_paired_speedup=comparable,
            mass_flow_cpu=reports['cpu']['mass_out_kg_per_m_s'],
            mass_flow_gpu=reports['kokkos']['mass_out_kg_per_m_s'],
            boundary_pressure_cpu=reports['cpu']['boundary_adjacent_mean_pressure_Pa'],
            boundary_pressure_gpu=reports['kokkos']['boundary_adjacent_mean_pressure_Pa']))
        pilot.write_json(out/'gpu_benchmark_report.json', summary)
    if pilot.sha(restart) != restart_hash:
        raise ValueError('Pilot restart changed during paired benchmark')
    summary['speedups'] = {}
    eligible = [r['seed'] for r in summary['comparisons'] if r['eligible_paired_speedup']]
    summary['eligible_speedup_seeds'] = eligible
    for key in ['warmup_loop_seconds', 'sampling_loop_seconds', 'wall_seconds']:
        if not eligible: break
        med = {b: statistics.median(r[key] for r in summary['measurements'] if r['backend']==b and r['seed'] in eligible)
               for b in ['cpu', 'kokkos']}
        summary['speedups'][key] = dict(cpu_16_ranks_median_s=med['cpu'], gpu_1_median_s=med['kokkos'],
                                       cpu_over_gpu=med['cpu']/med['kokkos'])
    summary['status'] = 'gpu_route_benchmark_complete'
    pilot.write_json(out/'gpu_benchmark_report.json', summary)
    (out/'GPU_BENCHMARK_COMPLETE').write_text('Execution/performance evidence only; campaign not submitted.\n')
    show_report(summary)
    print('SPARTA_GPU_BENCHMARK_COMPLETE TRAINING_DATA_APPROVED=False', flush=True)


def show_report(report):
    print('STATUS=', report['status'])
    print('ELIGIBLE_SPEEDUP_SEEDS=', report.get('eligible_speedup_seeds', []))
    for name, values in report.get('speedups', {}).items():
        print(f'{name}: CPU16={values["cpu_16_ranks_median_s"]:.3f}s GPU1={values["gpu_1_median_s"]:.3f}s CPU/GPU={values["cpu_over_gpu"]:.3f}')
    print('GRID=', report.get('grid'), 'PPC=', report.get('ppc_outlet_reference'),
          'INITIAL_PARTICLE_ESTIMATE=', report.get('initial_particles_estimate'))


def submit(root, base, ref, gpu='a40', new_run=False, partition='gpu-preempt', hold=False):
    if not re.fullmatch('[0-9a-f]{40}', ref): raise ValueError('Full commit SHA required')
    root, base = Path(root).resolve(), Path(base).resolve()
    (base/'runs').mkdir(parents=True, exist_ok=True)
    if (base/POINTER).exists() and not new_run:
        raise ValueError(f'Benchmark already recorded: {base/POINTER}. Use status or --new-run intentionally.')
    restart = base/'runs'/campaign.PILOT_RUN/'pilot'/'restart.final'
    if not restart.is_file() or not restart.stat().st_size:
        raise ValueError(f'Paired benchmark needs the successful CPU pilot restart: {restart}')
    previous = load(restart.parent/'case.json')
    if (previous['sparta_commit'] != pilot.SPARTA_COMMIT or previous['final_step'] != 60000
        or previous['nx'] != 1000 or previous['ny'] != 200 or previous['h_over_H'] != .5
        or previous['ppc_outlet_reference'] != 20):
        raise ValueError('Unexpected pilot restart metadata')
    for name in FILES:
        if not (root/name).is_file(): raise ValueError(f'Missing source file {name}')
    if shutil.disk_usage(base).free < 30*2**30:
        raise ValueError('Need 30 GiB free filesystem headroom for build and comparison outputs')
    out = Path(tempfile.mkdtemp(prefix=time.strftime('step-gpu-benchmark-%Y%m%dT%H%M%SZ-',time.gmtime()), dir=base/'runs'))
    code = out/'code'; code.mkdir()
    for name in FILES: shutil.copy2(root/name, code/name)
    (out/'code.sha256').write_text(''.join(f'{pilot.sha(code/n)}  code/{n}\n' for n in FILES))
    meta = dict(status='submitting', flowmllab_commit=ref, sparta_commit=pilot.SPARTA_COMMIT,
        restart=str(restart), restart_sha256=pilot.sha(restart), gpu_type=gpu, expected_compute_capability=ARCH[gpu][0],
        kokkos_arch=ARCH[gpu][1], cuda_module='cuda/12.6', mpi_module='openmpi/5.0.3-cuda12.6',
        out=str(out), cpu_ranks=16, gpu_ranks=1, jobs={}, training_data_approved=False)
    meta.update(particle_policy='retain successful pilot grid and particle weight',
                initial_particle_estimate=check_particle_budget(benchmark_row(campaign.SEEDS[0])),
                grid=[1000,200], ppc_outlet_reference=20, large_particle_probes=False,
                partition=partition, checkpoint_policy='warm particles + completed arms; full sampling windows',
                max_allocations=8, allocations=[], guards={})
    pilot.write_json(out/'manifest.json', meta)
    cmd = ['sbatch', '--parsable', *(['--account=' + os.environ['SBATCH_ACCOUNT']] if os.environ.get('SBATCH_ACCOUNT') else []), f'--partition={partition}',
        '--nodes=1', '--ntasks=16', '--cpus-per-task=1', '--gpus=1', f'--constraint={gpu}',
        '--mem=48G', '--time=04:00:00', '--job-name=step-gpu-bench', '--export=ALL',
        '--requeue', '--open-mode=append',
        f'--chdir={out}', f'--output={out}/slurm-%j.out', f'--error={out}/slurm-%j.err', str(code/'gpu_job.sh')]
    if hold: cmd.insert(1, '--hold')
    try:
        raw = subprocess.check_output(cmd, env=dict(os.environ, SPARTA_GPU_OUT=str(out)), text=True).strip()
        job = raw.split(';')[0]
        if not job.isdigit(): raise ValueError(f'Invalid sbatch result: {raw!r}')
        meta.update(status='submitted_held' if hold else 'submitted', jobs={'benchmark':job}, allocations=[job])
        (out/'JOB_ID').write_text(job+'\n')
    except Exception:
        meta['status']='submission_failed'; pilot.write_json(out/'manifest.json', meta); raise
    pilot.write_json(out/'manifest.json', meta)
    (base/POINTER).write_text(str(out)+'\n')
    print(f'OUT={out}\nGPU_BENCHMARK_JOB={job}\nGPU={gpu} CPU_REFERENCE_RANKS=16')
    print('Only the benchmark is submitted. Existing campaigns are unchanged.')
    return out, job


def status(out):
    out = Path(out)
    cfg = load(out/'manifest.json')
    print('OUT=', out)
    print('PARTITION=', cfg.get('partition'), 'ALLOCATIONS=', cfg.get('allocations'),
          'RECOVERY_GUARDS=', cfg.get('guards'))
    job = cfg['jobs'].get('benchmark')
    if job:
        print('JOB=', job)
        subprocess.run(['sacct', '-j', job, '--format=JobID%20,State%22,Elapsed,ExitCode,MaxRSS,NodeList%20'], check=False)
    path = out/'gpu_benchmark_report.json'
    if path.exists(): show_report(load(path))
    else: print('BENCHMARK_REPORT_NOT_YET_AVAILABLE')
    print('COMPLETED_ARMS=', len(list(out.glob('benchmark-*/COMPLETE.json'))),
          'COMMITTED_WARM_CHECKPOINTS=', len(list(out.glob('benchmark-*/attempts/*/WARM_CHECKPOINT.json'))))
    for path in sorted(out.glob('slurm-*.out'))+sorted(out.glob('slurm-*.err')):
        print('LOG=',path)
        subprocess.run(['tail','-n','25',str(path)], check=False)


def pack(out):
    out = Path(out).resolve()
    target = out/'gpu_benchmark_review.tar.gz'
    with tarfile.open(target, 'w:gz') as archive:
        for path in sorted(out.rglob('*')):
            if not path.is_file() or path == target: continue
            relative=path.relative_to(out)
            if relative.parts[0] in ['source', 'build-cpu', 'build-gpu', 'cmake-tools']: continue
            if path.name.startswith(('restart.', 'grid.', 'wall.')) or path.name=='fields.csv.gz': continue
            if path.stat().st_size < 5*2**20:
                archive.add(path, arcname=str(relative))
    print('REVIEW_PACK=', target)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    s=p.add_subparsers(dest='action', required=True)
    q=s.add_parser('submit'); q.add_argument('--root', type=Path, default=Path(__file__).parent)
    q.add_argument('--base', default=pilot.DEFAULT_BASE); q.add_argument('--ref', required=True)
    q.add_argument('--gpu', choices=list(ARCH), default='a40'); q.add_argument('--new-run', action='store_true')
    for name in ['run','status','pack']:
        s.add_parser(name).add_argument('--out', type=Path, required=True)
    a=p.parse_args()
    if a.action=='submit': submit(a.root,a.base,a.ref,a.gpu,a.new_run)
    elif a.action=='run': run(a.out)
    elif a.action=='status': status(a.out)
    elif a.action=='pack': pack(a.out)


if __name__=='__main__': main()
