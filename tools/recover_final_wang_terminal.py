"""Preserve an exact already submitted Wang run after an operational source changed."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
from threading import Lock
from time import monotonic

from tools.kaggle_parallel_vision import now, state_lock, write_json
from tools.run_final_wang_candidates import CandidateController, FINISHED, load_shard
from tools.run_t11_confidence_r10 import RUNS, ROOT, SOURCES, WEIGHTS, bind, checked, read, require, sha
from tools.run_goal37_temporal import complete_inventory


def recover(preparation, monitor_existing=False):
    shard = load_shard(preparation)
    with state_lock(RUNS/f"final_wang_account_{shard.job['account']}"):
        record = read(shard.receipt)
        require(record['status'] == 'requires_exact_reconciliation'
                and record.get('error') == 'A bound operational source changed'
                and record['submission_intent'] is True and record['version'] == 1
                and record['preparation'] == shard.preparation and record['jobs_manifest'] == shard.jobs_binding
                and all(a['status'] == 'terminal' for a in record['attempts']),
                'A stopped exact controller with a source-change record is required')
        old = shard.saved()
        official = read(checked(record['official_server_audit']))
        proof, = official['jobs']
        require(old['version_number'] == 1 and old['ref'] == record['ref'] == proof['ref']
                and official['status'] == 'verified' and proof['version'] == 1
                and proof['is_private'] and proof['enable_gpu']
                and old['source_fingerprint'] == proof['source_fingerprint'] == shard.fingerprint,
                'The exact original submission must be known before recovery')
        recovery = shard.work/'operational_source_recovery_01'
        recovery.mkdir(exist_ok=False)
        previous = recovery/'previous_controller.json'
        write_json(previous, record)
        current = {name: sha(ROOT/name) for name in SOURCES}
        require(current != record['source_sha256'], 'Expected the demonstrated operational source change')
        transition = dict(prior_controller=bind(previous), source_sha256=current, remote_submissions=0)
        if monitor_existing:
            record.update(status='rebound_exact_monitor_only', source_sha256=current, recovery=transition,
                          updated_at=now(), pid=os.getpid())
            write_json(shard.receipt, record)
            controller = CandidateController(shard)
            controller.audit()
            return controller.monitor(Lock())
        attempts = []
        for action, module, args in (
            ('status', 'tools.kaggle_parallel_vision', ['--action', 'status']),
            ('published_backup', 'tools.backup_vision_outputs', ['--input-weights-root', str(WEIGHTS)]),
        ):
            require(all(sha(ROOT/name) == digest for name,digest in current.items()),
                    'An operational source changed during read-only recovery')
            log = recovery/f'{action}.log'
            started, clock = now(), monotonic()
            with log.open('xb') as stream:
                result = subprocess.run([sys.executable, '-m', module, *args, '--jobs', str(shard.jobs),
                                         '--state', str(shard.state)], stdout=stream, stderr=subprocess.STDOUT, check=False)
            attempts.append(dict(action=action, status='terminal', started_at=started, wall_seconds=monotonic()-clock,
                                 completed_at=now(), exit_code=result.returncode, log=str(log)))
            write_json(recovery/'read_only_attempts.json', attempts)
            require(result.returncode == 0, f'Read-only {action} requires review. See {log}')
            saved = shard.saved()
            require(saved['version_number'] == 1 and saved['ref'] == old['ref']
                    and saved['source_fingerprint'] == old['source_fingerprint'], 'Exact version differs')
            require(saved['status'] in FINISHED, 'Original notebook remains active. Resume exact monitoring only.')
        require(complete_inventory(shard.work, shard.job, saved), 'Exact published inventory still incomplete')
        terminal = shard.work/'terminal_deployment_01.json'
        require(not terminal.exists(), 'Original terminal already exists; review it instead')
        write_json(terminal, read(shard.state))
        phase = 'native_artifacts_preserved' if saved['status'] == 'COMPLETE' else 'technical_failure_preserved'
        record.update(status=phase, exact_status=saved['status'], terminal=bind(terminal), pid=os.getpid(),
                      inventory=bind(shard.inventory), updated_at=now(), attempts=record['attempts']+attempts,
                      recovery=dict(transition, read_only_attempts=bind(recovery/'read_only_attempts.json')))
        write_json(shard.receipt, record)
        print(phase, shard.job['kernel_slug'], flush=True)
        return phase == 'native_artifacts_preserved'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preparation', type=Path, required=True)
    parser.add_argument('--monitor-existing', action='store_true')
    opts = parser.parse_args()
    raise SystemExit(0 if recover(opts.preparation, opts.monitor_existing) else 2)
