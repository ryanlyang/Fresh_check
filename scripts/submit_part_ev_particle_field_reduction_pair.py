#!/usr/bin/env python3
"""Preview/freeze exactly one paired-reduction A100 job; no production actions."""
import argparse
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def load_launcher_support():
    path = Path(__file__).with_name('submit_part_ev_particle_field_precision_diagnostic.py')
    spec = importlib.util.spec_from_file_location('_pf_reduction_pair_launcher_support', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


L = load_launcher_support()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--submit', action='store_true', help='Freeze files and submit one paired diagnostic job')
    args = parser.parse_args(argv)
    if args.campaign.is_symlink():
        raise ValueError('Symlinked campaign is forbidden')
    campaign = args.campaign.resolve(strict=True)
    python, account = L.authenticate(campaign)
    output = L.output_path(args.output, campaign)
    command = [v.replace('--job-name=evpf_precision_diag', '--job-name=evpf_reduce_pair') for v in L.request(output, account)]
    files = {'diagnose.py': ROOT / 'scripts/diagnose_part_ev_particle_field_reduction_pair.py',
             'diagnose_part_ev_particle_field_forward.py': ROOT / 'scripts/diagnose_part_ev_particle_field_forward.py',
             'diagnose_part_ev_particle_field_precision.py': ROOT / 'scripts/diagnose_part_ev_particle_field_precision.py'}
    if not all(path.is_file() for path in files.values()):
        raise ValueError('Complete paired diagnostic/support source is required')
    print(json.dumps(dict(preview_only=not args.submit, diagnostic_only=True, authorizes_training=False,
        campaign=str(campaign), output=str(output), python=str(python), request=command,
        reduction_arms=[True, False], arm_order='counterbalanced across fixed sixteen cases',
        production_setting_changed=False), indent=2), flush=True)
    if not args.submit:
        return 0
    if not shutil.which('sbatch') or not shutil.which('sha256sum') or not python.is_file():
        raise ValueError('SPORC sbatch, sha256sum and original interpreter are required')
    output.mkdir(parents=True, exist_ok=False)
    for name, path in files.items():
        shutil.copyfile(path, output / name)
    (output / 'worker.sh').write_text(L.worker_text(output, campaign / 'source', python), encoding='utf-8', newline='\n')
    (output / 'diagnostic.sha256').write_text(''.join(L.digest(output / name) + '  ' + name + '\n' for name in (*files, 'worker.sh')),
        encoding='utf-8', newline='\n')
    identity = dict(diagnostic_only=True, authorizes_training=False, campaign=str(campaign), request=command,
        reduction_arms=[True, False], source_manifest_sha256=L.digest(campaign / 'source_manifest.json'),
        launch_sha256=L.digest(campaign / 'launch.json'), launcher_sha256=L.digest(__file__),
        launcher_support_sha256=L.digest(L.__file__))
    (output / 'request.json').write_text(json.dumps(identity, indent=2) + '\n', encoding='utf-8')
    env = L.environment()
    preflight = subprocess.run([command[0], '--test-only', *command[1:]], env=env, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (output / 'preflight.txt').write_text(preflight.stdout, encoding='utf-8')
    preflight.check_returncode()
    (output / 'submission_intent.json').write_text(json.dumps(identity, indent=2) + '\n', encoding='utf-8')
    submitted = subprocess.run(command, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    (output / 'sbatch_stdout.txt').write_text(submitted.stdout, encoding='utf-8')
    (output / 'sbatch_stderr.txt').write_text(submitted.stderr, encoding='utf-8')
    submitted.check_returncode()
    response = submitted.stdout.strip()
    if not re.fullmatch(r'[1-9][0-9]*(?:;[A-Za-z0-9_.-]+)?', response):
        raise ValueError('Ambiguous scheduler response; inspect saved response/queue before any new submission')
    job = response.split(';', 1)[0]
    (output / 'job_id.txt').write_text(job + '\n', encoding='utf-8')
    print(f'Diagnostic job: {job}\nReport: {output / "report.json"}\n'
        f'Per-case evidence: {output / "cases"}\nLogs: {output}/diagnostic_{job}.out and .err\n'
        'Both settings run in this single job. No production submission.', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
