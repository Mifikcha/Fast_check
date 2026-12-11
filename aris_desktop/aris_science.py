"""Small, dependency-free contracts for durable ARIS scientific evidence."""
from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile

TASK_STATES = ('ASSIGNED', 'PREPARING', 'COMPUTING', 'COMPUTED', 'VALIDATING',
               'PACKAGING', 'AWAITING_REVIEW', 'REVIEWED', 'FAILED', 'STOPPED')
STAGE_ORDER = ('data_preparation', 'training', 'prediction', 'metrics',
               'statistics', 'validation', 'plots', 'packaging', 'delivery', 'review')
REVIEW_LEVELS = ('R0_TEXT_ONLY', 'R1_ARTIFACTS_RECEIVED', 'R2_NUMERICALLY_REPRODUCED',
                 'R3_EXPERIMENT_REPRODUCED', 'R4_INDEPENDENT_CONFIRMATION')
_SCALE_NS = {'s': 1_000_000_000, 'ms': 1_000_000, 'us': 1_000, 'ns': 1}
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def _datetime_ns(value):
    delta = value - _EPOCH
    return ((delta.days * 86_400 + delta.seconds) * 1_000_000_000
            + delta.microseconds * 1_000)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def normalize_timestamp_ns(value, unit=None) -> int:
    """Normalize aware ISO-8601 or explicitly unit-tagged epoch values to UTC ns."""
    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError('Datetime values require an explicit UTC offset')
        value = value.astimezone(timezone.utc)
        return _datetime_ns(value)
    if isinstance(value, (int, float, Decimal)) and not isinstance(value, bool):
        if unit not in _SCALE_NS:
            raise ValueError('Numeric timestamps require unit s, ms, us, or ns')
        try:
            return int(Decimal(str(value)) * _SCALE_NS[unit])
        except (InvalidOperation, ValueError, OverflowError) as error:
            raise ValueError(f'Invalid numeric timestamp: {value!r}') from error
    if not isinstance(value, str) or not value.strip():
        raise ValueError('Timestamp must be a non-empty ISO-8601 string or numeric epoch')
    value = value.strip()
    if re.fullmatch(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)', value):
        return normalize_timestamp_ns(Decimal(value), unit)
    match = re.fullmatch(r'(\d{4}-\d\d-\d\d[T ]\d\d:\d\d:\d\d)(?:\.(\d{1,9}))?(Z|[+-]\d\d:\d\d)', value)
    if not match:
        raise ValueError('Timestamp strings must include an explicit UTC offset')
    base, fraction, zone = match.groups()
    dt = datetime.fromisoformat(base + ('+00:00' if zone == 'Z' else zone)).astimezone(timezone.utc)
    seconds = _datetime_ns(dt) // 1_000_000_000
    nanos = int((fraction or '').ljust(9, '0') or '0')
    return seconds * 1_000_000_000 + nanos


def validate_time_series(rows, contract):
    """Validate key uniqueness, timestamp units/availability, and causal ordering."""
    if not rows or not isinstance(contract, dict):
        raise ValueError('Rows and an explicit time-series contract are required')
    key = contract.get('observation_id')
    timestamp_columns = contract.get('timestamps')
    if not key or not isinstance(timestamp_columns, dict) or not timestamp_columns:
        raise ValueError('Contract requires observation_id and timestamp column declarations')
    required = set(contract.get('required_columns', []))
    missing_columns = (set([key, *timestamp_columns]) | required | set(contract.get('types', {}))) - set(rows[0])
    if missing_columns:
        raise ValueError(f'Missing contract columns: {sorted(missing_columns)}')
    seen = set()
    normalized = []
    for index, row in enumerate(rows):
        for column in required:
            if row.get(column) in (None, ''):
                raise ValueError(f'Missing required value for {column} at row {index}')
        ident = row.get(key)
        if ident in (None, '') or ident in seen:
            raise ValueError(f'Missing or duplicate observation key at row {index}: {ident!r}')
        seen.add(ident)
        converted = {name: normalize_timestamp_ns(row.get(name), timestamp_columns[name])
                     for name in timestamp_columns}
        availability = contract.get('availability_order', [])
        for earlier, later in availability:
            if earlier not in converted or later not in converted:
                raise ValueError(f'Unknown availability-order column: {earlier}, {later}')
            if converted[earlier] > converted[later]:
                raise ValueError(f'Causal timestamp order fails at row {index}: {earlier} > {later}')
        normalized.append(converted)
    type_rules = contract.get('types', {})
    for column, kind in type_rules.items():
        for index, row in enumerate(rows):
            value = row.get(column)
            try:
                valid = (isinstance(value, str) and value != '') if kind == 'string' else (
                    int(value) == float(value) if kind == 'integer' else
                    math.isfinite(float(value)) if kind == 'number' else False)
            except (TypeError, ValueError, OverflowError):
                valid = False
            if not valid:
                raise ValueError(f'Column type check failed: {column} row {index} expected {kind}')
    expected_rows = contract.get('expected_rows')
    if expected_rows is not None and len(rows) != expected_rows:
        raise ValueError(f'Expected {expected_rows} rows, observed {len(rows)}')
    return {'status': 'PASS', 'rows': len(rows), 'unique_observations': len(seen),
            'timestamp_columns': {name: unit for name, unit in timestamp_columns.items()},
            'availability_order_checks': len(contract.get('availability_order', []))}


def validate_keyed_join(left, right, keys, *, expected_rows=None, timestamp_units=None):
    """Fail before an expensive run if key types, uniqueness, or coverage disagree."""
    if not left or not right or not keys or not isinstance(keys, (list, tuple)):
        raise ValueError('Both tables and one or more join keys are required')
    timestamp_units = timestamp_units or {}

    def keyset(rows, side):
        missing = set(keys) - set(rows[0])
        if missing:
            raise ValueError(f'{side} table lacks join columns: {sorted(missing)}')
        values = []
        seen = set()
        for index, row in enumerate(rows):
            key = []
            for name in keys:
                value = row.get(name)
                if value in (None, ''):
                    raise ValueError(f'{side} table has a null join key {name} at row {index}')
                normalized = normalize_timestamp_ns(value, timestamp_units[name]) if name in timestamp_units else value
                key.append((type(normalized).__name__, normalized))
            try:
                identity = tuple(key)
                duplicate = identity in seen
                seen.add(identity)
            except TypeError as error:
                raise ValueError(f'{side} join key is not hashable at row {index}') from error
            if duplicate:
                raise ValueError(f'{side} join keys are not unique; use a declared composite key or aggregate first')
            values.append(identity)
        return set(values)

    left_keys, right_keys = keyset(left, 'left'), keyset(right, 'right')
    if left_keys != right_keys:
        raise ValueError(f'Join coverage differs: left_only={len(left_keys-right_keys)}, right_only={len(right_keys-left_keys)}')
    if expected_rows is not None and len(left_keys) != expected_rows:
        raise ValueError(f'Expected {expected_rows} joined rows, observed {len(left_keys)}')
    return {'status': 'PASS', 'joined_rows': len(left_keys), 'join_keys': list(keys),
            'timestamp_units': timestamp_units}


def advance_task(record, state, *, stage=None, outputs=(), compute_delta=None):
    if state not in TASK_STATES:
        raise ValueError(f'Unknown ARIS task state: {state}')
    previous = record.get('state')
    allowed = {
        None: {'ASSIGNED'}, 'ASSIGNED': {'PREPARING', 'STOPPED'},
        'PREPARING': {'COMPUTING', 'FAILED', 'STOPPED'},
        'COMPUTING': {'COMPUTED', 'FAILED', 'STOPPED'},
        'COMPUTED': {'VALIDATING', 'FAILED', 'STOPPED'},
        'VALIDATING': {'PACKAGING', 'FAILED', 'STOPPED'},
        'PACKAGING': {'AWAITING_REVIEW', 'FAILED', 'STOPPED'},
        'AWAITING_REVIEW': {'REVIEWED', 'FAILED', 'STOPPED'},
        'FAILED': {'PREPARING', 'COMPUTING', 'COMPUTED', 'VALIDATING', 'PACKAGING',
                   'AWAITING_REVIEW', 'REVIEWED', 'STOPPED'},
        'REVIEWED': set(), 'STOPPED': set(),
    }
    if state != previous and state not in allowed.get(previous, set()):
        raise ValueError(f'Invalid ARIS task transition: {previous} -> {state}')
    history = record.setdefault('state_history', [])
    if state != previous:
        history.append({'state': state, 'at_utc': datetime.now(timezone.utc).isoformat()})
    record['state'] = state
    if stage is not None:
        if stage not in STAGE_ORDER:
            raise ValueError(f'Unknown scientific stage: {stage}')
        checkpoints = record.setdefault('stage_checkpoints', {})
        old = checkpoints.get(stage)
        if old and old.get('status') == 'COMPLETE':
            raise ValueError(f'Completed stage is immutable: {stage}')
        files = []
        for item in outputs:
            path = Path(item).resolve(strict=True)
            if not path.is_file():
                raise ValueError(f'Stage output is not a file: {item}')
            files.append({'path': str(path), 'bytes': path.stat().st_size, 'sha256': sha256_file(path)})
        checkpoints[stage] = {'status': 'COMPLETE', 'completed_at_utc': datetime.now(timezone.utc).isoformat(),
                              'outputs': files}
    if compute_delta is not None:
        if not isinstance(compute_delta, (int, float)) or compute_delta < 0:
            raise ValueError('Compute delta must be a non-negative number')
        record['compute_accounting_seconds'] = record.get('compute_accounting_seconds', 0.0) + compute_delta
    return record


def checkpoint_stage(path, stage, status, outputs=(), *, details=None):
    if stage not in STAGE_ORDER or status not in ('STARTED', 'COMPLETE', 'FAILED', 'SKIPPED', 'NOT_RECORDED'):
        raise ValueError('Invalid scientific stage checkpoint')
    path = Path(path)
    try:
        record = json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError:
        record = {'schema_version': 1, 'stages': {}}
    previous = record.setdefault('stages', {}).get(stage, {})
    if previous.get('status') == 'COMPLETE':
        if status == 'COMPLETE' and previous.get('outputs') == [
                {'path': str(Path(item).resolve()), 'bytes': Path(item).stat().st_size,
                 'sha256': sha256_file(Path(item))} for item in outputs]:
            return record
        raise ValueError(f'Completed stage is immutable: {stage}')
    output_records = []
    for item in outputs:
        target = Path(item).resolve(strict=True)
        if not target.is_file():
            raise ValueError(f'Stage output is not a file: {item}')
        output_records.append({'path': str(target), 'bytes': target.stat().st_size,
                               'sha256': sha256_file(target)})
    record['stages'][stage] = {'status': status, 'updated_at_utc': datetime.now(timezone.utc).isoformat(),
                               'outputs': output_records, 'details': details or {}}
    atomic_json(path, record)
    return record


def has_durable_workflow_checkpoint(path):
    try:
        record = json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return False
    core = {'data_preparation', 'training', 'prediction', 'metrics', 'statistics', 'validation', 'plots'}
    for stage, entry in record.get('stages', {}).items():
        if stage not in core or entry.get('status') != 'COMPLETE' or not entry.get('outputs'):
            continue
        if all((Path(item['path']).is_file()
                and Path(item['path']).stat().st_size == item['bytes']
                and sha256_file(Path(item['path'])) == item['sha256']) for item in entry['outputs']):
            return True
    return False


def review_level(evidence):
    """Return the highest evidenced level; receipt alone never implies reproduction."""
    if not isinstance(evidence, dict):
        return REVIEW_LEVELS[0]
    level = 0
    receipt = evidence.get('delivery_receipt') or {}
    if receipt.get('delivered') is True and receipt.get('content_observations'):
        level = 1
    numeric = evidence.get('numeric_reproduction') or {}
    numeric_file = Path(str(numeric.get('evidence_path', '')))
    numeric_file_ok = False
    try:
        proof = json.loads(numeric_file.read_text(encoding='utf-8'))
        numeric_file_ok = (numeric_file.is_file() and sha256_file(numeric_file) == numeric.get('evidence_sha256')
            and proof.get('command') == numeric.get('command') and proof.get('exit_code') == 0
            and proof.get('computed_result') == numeric.get('computed_result'))
    except (OSError, json.JSONDecodeError, AttributeError):
        pass
    if (level >= 1 and numeric.get('executed') is True and numeric.get('exit_code') == 0
            and numeric.get('tool') and numeric.get('command') and numeric.get('computed_result') is not None
            and numeric_file_ok):
        level = 2
    experiment = evidence.get('experiment_reproduction') or {}
    experiment_file = Path(str(experiment.get('evidence_path', '')))
    experiment_file_ok = experiment_file.is_file() and sha256_file(experiment_file) == experiment.get('outputs_sha256')
    if (level >= 2 and experiment.get('completed') is True and experiment.get('run_id')
            and experiment_file_ok):
        level = 3
    independent = evidence.get('independent_confirmation') or {}
    independent_file = Path(str(independent.get('evidence_path', '')))
    independent_file_ok = independent_file.is_file() and sha256_file(independent_file) == independent.get('result_sha256')
    if (level >= 3 and independent.get('protocol_frozen') is True and independent.get('sample_id')
            and independent.get('outside_training_validation') is True
            and independent_file_ok):
        level = 4
    return REVIEW_LEVELS[level]


def create_review_bundle(source_dir, output_dir, *, research_id, iteration, question,
                         hypothesis, result, compute_accounting, primary_csv=None,
                         source_paths=None):
    source_dir, output_dir = Path(source_dir).resolve(), Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    files = {path.name: path for path in (source_paths or source_dir.iterdir()) if path.is_file()}
    required = ('experiment.py', 'config.json', 'results.json', 'validation.json')
    missing = [name for name in required if name not in files]
    if missing:
        raise ValueError(f'Cannot create review bundle; missing: {missing}')
    csvs = [files[primary_csv]] if primary_csv and primary_csv in files else []
    if not csvs:
        csvs = [path for name, path in files.items() if path.suffix.lower() == '.csv']
        csvs.sort(key=lambda path: (not re.match(r'(primary|predictions?|forecast)', path.stem, re.I),
                                   -path.stat().st_size, path.name.lower()))
    if not csvs:
        raise ValueError('Review bundle requires primary numeric results in CSV form')
    primary = csvs[0]
    copied = {}
    for name in ('experiment.py', 'config.json', 'results.json', 'validation.json'):
        target = output_dir / name
        shutil.copy2(files[name], target)
        copied[name] = target
    workflow = files.get('scientific_stages.json')
    if workflow:
        shutil.copy2(workflow, output_dir / 'workflow.json')
        copied['workflow.json'] = output_dir / 'workflow.json'
    shutil.copy2(primary, output_dir / 'primary_results.csv')
    copied['primary_results.csv'] = output_dir / 'primary_results.csv'
    prereg = files.get('preregistration.json')
    if prereg:
        shutil.copy2(prereg, output_dir / 'preregistration.json')
        try:
            preregistration = json.loads(prereg.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError):
            preregistration = None
    else:
        atomic_json(output_dir / 'preregistration.json', {'status': 'NOT_RECORDED', 'reason': 'No source preregistration was present'})
        preregistration = None
    hypothesis_text = hypothesis
    if not hypothesis_text and isinstance(preregistration, dict):
        hypothesis_text = preregistration.get('hypothesis')
    if not hypothesis_text:
        hypothesis_text = 'NOT_RECORDED'
    if not isinstance(hypothesis_text, str):
        hypothesis_text = json.dumps(hypothesis_text, ensure_ascii=False)
    provenance_path = next((files[n] for n in ('provenance.json', 'source_provenance.json', 'forecast_provenance.json') if n in files), None)
    try:
        provenance_report = json.loads(provenance_path.read_text(encoding='utf-8')) if provenance_path else None
    except (OSError, json.JSONDecodeError):
        provenance_report = {'status': 'INCOMPLETE', 'reason': 'Source provenance report is unreadable'}
    source_manifest = []
    for path in sorted(set(files.values()), key=lambda item: item.name.lower()):
        try:
            location = path.relative_to(source_dir).as_posix()
        except ValueError:
            location = path.name
        source_manifest.append({'name': path.name, 'location': location,
                                'bytes': path.stat().st_size, 'sha256': sha256_file(path)})
    atomic_json(output_dir / 'provenance.json', {
        'status': 'RECORDED' if provenance_report else 'INCOMPLETE',
        'source_report': provenance_report,
        'controller_verified_artifacts': source_manifest,
    })
    atomic_json(output_dir / 'compute_accounting.json', compute_accounting)
    result_text = json.dumps(result, ensure_ascii=False, indent=2)
    report = files.get('report.md')
    interpretation = report.read_text(encoding='utf-8-sig') if report else ''
    summary = interpretation.split('## Научно-технический отчет', 1)[0].strip()
    limits = result.get('limitations', 'Not recorded') if isinstance(result, dict) else 'Not recorded'
    stage_file = files.get('scientific_stages.json')
    stage_record = json.loads(stage_file.read_text(encoding='utf-8')) if stage_file else {}
    unrecorded = [stage for stage in STAGE_ORDER
                  if (stage_record.get('stages', {}).get(stage) or {}).get('status') not in ('COMPLETE', 'SKIPPED')]
    readme = (f'# Review bundle — {research_id}, iteration {iteration}\n\n'
        f'**Research question:** {question}\n\n**Hypothesis:** {hypothesis_text}\n\n'
        f'## Primary result\n\n{result_text}\n\n## Interpretation\n\n{summary or "Not recorded in executor report."}\n\n'
        f'## Limitations\n\n{limits}\n\n## Files\n\n'
        '- `preregistration.json`: protocol captured before results, or explicit NOT_RECORDED.\n'
        '- `experiment.py`: experiment source.\n- `config.json`: effective configuration.\n'
        '- `primary_results.csv`: selected machine-readable primary observations.\n'
        '- `results.json`: executor result record.\n- `validation.json`: invariant checks.\n'
        '- `provenance.json`: source/data lineage, or explicit INCOMPLETE.\n'
        '- `compute_accounting.json`: cumulative task and run timing.\n'
        '- `workflow.json`: completed, skipped, and missing stage checkpoints.\n'
        '- `manifest.json`: byte size and SHA-256 for bundle files.\n'
        '- `diagnostics.png`: included when a PNG diagnostic exists.\n\n'
        + ('## Incomplete stage records\n\n' + ', '.join(unrecorded) + '\n\n'
           if unrecorded else '')
        + '## Reproduction\n\nThe bundle preserves the experiment source and configuration. Use the run command and '
        'environment declared by the executor in `config.json` or its report; external source datasets '
        'and large model checkpoints may remain in immutable local storage and are not presumed included.\n')
    (output_dir / 'README.md').write_text(readme, encoding='utf-8', newline='\n')
    copied['README.md'] = output_dir / 'README.md'
    diagnostic = next((path for name, path in files.items() if path.suffix.lower() == '.png' and
                       re.search(r'(diagnostic|figure|plot)', name, re.I)), None)
    if diagnostic:
        shutil.copy2(diagnostic, output_dir / 'diagnostics.png')
        copied['diagnostics.png'] = output_dir / 'diagnostics.png'
    entries = {name: {'bytes': path.stat().st_size, 'sha256': sha256_file(path)}
               for name, path in sorted(copied.items())}
    atomic_json(output_dir / 'manifest.json', {'research_id': research_id, 'iteration': iteration,
                                                'files': entries})
    return output_dir


def register_bundle(registry_path, bundle_dir, *, research_id, task_id, iteration, review_level_value='R0_TEXT_ONLY'):
    bundle_dir = Path(bundle_dir).resolve()
    if review_level_value not in REVIEW_LEVELS:
        raise ValueError('Invalid review level')
    manifest_path = bundle_dir / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    for name, meta in manifest['files'].items():
        path = bundle_dir / name
        if not path.is_file() or path.stat().st_size != meta['bytes'] or sha256_file(path) != meta['sha256']:
            raise ValueError(f'Artifact registry refused missing or changed artifact: {name}')
    registry_path = Path(registry_path)
    try:
        records = json.loads(registry_path.read_text(encoding='utf-8'))
    except FileNotFoundError:
        records = []
    try:
        relative = bundle_dir.relative_to(registry_path.parent.resolve()).as_posix()
    except ValueError as error:
        raise ValueError('Artifact registry bundles must remain within their run directory') from error
    record = {'research_id': research_id, 'task_id': task_id, 'iteration': iteration,
              'bundle_path': str(bundle_dir), 'bundle_relative_path': relative,
              'manifest_sha256': sha256_file(manifest_path),
              'review_level': review_level_value, 'recorded_at_utc': datetime.now(timezone.utc).isoformat()}
    records = [item for item in records if (item['research_id'], item['iteration']) != (research_id, iteration)]
    records.append(record)
    atomic_json(registry_path, records)
    return record


def resolve_registered_bundle(registry_path, record):
    registry_path = Path(registry_path)
    bundle = (registry_path.parent / record['bundle_relative_path']).resolve()
    manifest = bundle / 'manifest.json'
    if not manifest.is_file() or sha256_file(manifest) != record.get('manifest_sha256'):
        raise ValueError('Registered artifact bundle is missing or its manifest changed')
    entries = json.loads(manifest.read_text(encoding='utf-8')).get('files', {})
    for name, metadata in entries.items():
        path = (bundle / name).resolve()
        if (not path.is_relative_to(bundle) or not path.is_file()
                or path.stat().st_size != metadata.get('bytes')
                or sha256_file(path) != metadata.get('sha256')):
            raise ValueError(f'Registered artifact is missing or changed: {name}')
    return bundle
