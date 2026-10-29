"""Create an explicit human trial table and deterministic reserved groups.

The source checkout must already be available locally and pinned. Actual MATLAB
files, rather than notebook summaries, are the observations. Every result row is
retained, including rows with missing metadata, invalid values or no image match.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import zipfile
import xml.etree.ElementTree as ET

import numpy as np
from scipy.io import loadmat

from .contract import (PINNED_ANALYSIS_COMMIT, REPOSITORY_URL, TASK_CLASSES,
                       TIMING_CONTRACT, VISION_CLASSES, category, number,
                       parse_stimulus_name, text)


NS = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git(repo, *args):
    result = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, check=True)
    return result.stdout


def _git_metadata(repo, expected_commit):
    commit = _git(repo, "rev-parse", "HEAD").decode().strip()
    if commit != expected_commit:
        raise ValueError("Experiment source commit differs from the explicitly pinned commit")
    if _git(repo, "diff", "--name-only", "HEAD").strip():
        raise ValueError("Tracked experiment source or observations changed after checkout")
    entries = {}
    for item in _git(repo, "ls-tree", "-r", "-z", "HEAD").split(b"\0"):
        if item:
            header, name = item.split(b"\t", 1)
            mode, kind, blob = header.decode().split()
            if kind == "blob":
                entries[name.decode("utf-8")] = blob
    return dict(url=REPOSITORY_URL, branch="analysis", pinned_commit=commit,
                tracked_checkout_changed=False), entries


def _source_evidence(repo, blobs):
    required = ("confidenceStartTime = GetSecs", "decisionTimes(trial) = currentTime - confidenceStartTime",
                "reactionTimes(trial) = currentTime - confidenceStartTime",
                "confidence = ((angle - startAngle) / (endAngle - startAngle)) * 100")
    main = _git(repo, "show", "HEAD:main.m").decode("utf-8-sig")
    if not all(token in main for token in required):
        raise ValueError("Pinned MATLAB source does not establish the expected time/confidence semantics")
    evidence = []
    for relative in ("main.m", "taskConfig.m", "sessionGenerator.m", "getSubjectInfo.m"):
        path = repo / relative
        if path.is_file():
            # Git's Windows checkout may convert LF to CRLF. Bind semantic
            # evidence to canonical blob bytes and also hash the local checkout.
            payload = _git(repo, "show", "HEAD:"+relative)
            git_hash = hashlib.sha1(b"blob "+str(len(payload)).encode()+b"\0"+payload).hexdigest()
            if git_hash != blobs[relative]:
                raise ValueError("Experimental source bytes differ from their Git blob")
            evidence.append(dict(path=relative, working_file_sha256=sha256(path),
                                 canonical_sha256=hashlib.sha256(payload).hexdigest(), git_blob_sha1=git_hash))
    lines = main.splitlines()
    return dict(files=evidence, event_lines={token: next(i+1 for i,line in enumerate(lines) if token in line) for token in required},
                timing_contract=TIMING_CONTRACT)


def read_metadata_xlsx(path):
    """Read the single-sheet MATLAB metadata export without a spreadsheet engine."""
    with zipfile.ZipFile(path) as archive:
        shared = []
        if "xl/sharedStrings.xml" in archive.namelist():
            root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
            shared = ["".join(value.itertext()) for value in root.findall("s:si", NS)]
        worksheets = sorted(name for name in archive.namelist() if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", name))
        if len(worksheets) != 1:
            raise ValueError("Expected one metadata worksheet")
        rows = []
        root = ET.fromstring(archive.read(worksheets[0]))
        for row in root.findall("s:sheetData/s:row", NS):
            values = [None]*5
            for cell in row.findall("s:c", NS):
                address = cell.attrib.get("r", "")
                column = re.match(r"[A-Z]+", address)
                if not column or len(column.group()) != 1 or not "A" <= column.group() <= "E":
                    continue
                index = ord(column.group())-ord("A")
                value = cell.find("s:v", NS)
                raw = value.text if value is not None else None
                kind = cell.attrib.get("t")
                if kind == "s" and raw is not None:
                    raw = shared[int(raw)]
                elif kind == "inlineStr":
                    inline = cell.find("s:is", NS)
                    raw = "".join(inline.itertext()) if inline is not None else None
                values[index] = text(raw) if raw is not None else None
            if not any(value is not None for value in values):
                continue
            if str(values[0]).lower() == "block":
                continue
            block, label = number(values[0]), number(values[3])
            if block is None or block != int(block) or label is None or label != int(label):
                raise ValueError("Metadata worksheet does not match Block/ImageName/NoiseLevel/Label/MaskName schema")
            rows.append(dict(block=int(block), image_name=values[1], noise_code=values[2],
                             label_task=int(label), mask_name=values[4], worksheet_row=int(row.attrib["r"])))
    return rows


def _vector(data, name):
    if name not in data:
        return []
    value = np.asarray(data[name])
    return value.reshape(-1).tolist()


def _item(values, index):
    return values[index] if index < len(values) else None


def _session_names(path, block):
    name_key, label_key = f"block{block}_names", f"block{block}_labels"
    # Skip large pixel/mask arrays. Only names and source-order labels are read.
    value = loadmat(path, simplify_cells=True, variable_names=[name_key, label_key])
    if name_key not in value or label_key not in value:
        raise ValueError("Session MAT is missing the named block metadata")
    names = [text(v) for v in np.asarray(value[name_key]).reshape(-1)]
    labels = np.asarray(value[label_key]).reshape(-1).tolist()
    return [dict(block=block, image_name=name, noise_code=None, label_task=number(label),
                 mask_name=None, worksheet_row=None) for name, label in zip(names, labels)], len(names), len(labels)


def _metadata(repo, task, subject, block, folder, cache):
    key = (task, subject, block)
    if key in cache:
        return cache[key]
    excel = folder / f"{subject}_metadata_table.xlsx"
    session = folder / f"subject{subject}_{task.replace('class','-class')}_session.mat"
    if session.is_file():
        try:
            rows, n_names, n_labels = _session_names(session, block)
            flags = [] if n_names == n_labels else ["session_name_label_length_mismatch"]
            provenance = dict(path=session.relative_to(repo).as_posix(), kind="session_block_names_and_labels", sha256=sha256(session))
            if excel.is_file():
                alternative = [row for row in read_metadata_xlsx(excel) if row['block']==block]
                disagreements = sum(text(a['image_name'])!=text(b['image_name']) or number(a['label_task'])!=number(b['label_task'])
                    for a,b in zip(rows,alternative)) + abs(len(rows)-len(alternative))
                provenance['alternative_worksheet'] = dict(path=excel.relative_to(repo).as_posix(), sha256=sha256(excel),
                    conflicting_rows=disagreements, rows=len(alternative))
                if disagreements:
                    flags.append('metadata_sources_disagree_session_selected')
            result = rows, provenance, flags
        except Exception as exc:
            result = [], dict(path=session.relative_to(repo).as_posix(), kind="unreadable_session_metadata"), ["session_metadata_read_error:"+type(exc).__name__]
    elif excel.is_file():
        all_rows = read_metadata_xlsx(excel)
        rows = [row for row in all_rows if row["block"] == block]
        result = rows, dict(path=excel.relative_to(repo).as_posix(), kind="explicit_metadata_worksheet", sha256=sha256(excel)), []
    else:
        result = [], dict(path=None, kind="missing"), ["image_metadata_unavailable"]
    cache[key] = result
    return result


def vision_index(inventory_root):
    """Use exact reference-profile sample manifests and bind all source hashes."""
    index, provenance = defaultdict(list), []
    for task, filename in (("3class", "3class-both.json"), ("4class", "4class-reference.json")):
        inventory_path = Path(inventory_root) / filename
        inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
        for item in inventory["files"]:
            match = re.search(r"/v31_reference/[^/]+/cache/samples_(train_clean|test_clean|test_noisy)\.json$", item["name"])
            if not match:
                continue
            path = Path(item["local_path"])
            if item.get("backup_status") not in ("verified", "downloaded") or sha256(path) != item["sha256"]:
                raise ValueError("Vision sample manifest lacks a verified local hash")
            rows = json.loads(path.read_text(encoding="utf-8"))
            provenance.append(dict(task=task, split=match[1], path=str(path), sha256=item["sha256"], count=len(rows)))
            for sample_index, sample in enumerate(rows):
                key = (task, sample["source_id"], float(sample["noise_level"]))
                index[key].append(dict(split=sample["split"], sample_index=sample_index,
                    relative_path=sample["relative_path"], label=sample["label"], class_name=sample["class_name"]))
    if {entry["task"] for entry in provenance} != set(TASK_CLASSES):
        raise ValueError("Both task sample manifests are required")
    return index, provenance


def reserved_groups(groups, *, seed, namespace, fraction=.2):
    unique = sorted(set(groups))
    count = math.ceil(fraction*len(unique)) if unique else 0
    ranked = sorted(unique, key=lambda value: hashlib.sha256(f"{seed}|{namespace}|{value}".encode()).hexdigest())
    return ranked[:count]


def assign_reservations(rows, seed=0):
    subjects = {}
    for task in TASK_CLASSES:
        subjects[task] = reserved_groups([row["subject_id"] for row in rows if row["task"] == task], seed=seed, namespace="subject:"+task)
    sources = reserved_groups([row["source_id"] for row in rows if row["source_id"]], seed=seed, namespace="source_image")
    source_set = set(sources)
    for row in rows:
        reserved_subject = row["subject_id"] in subjects[row["task"]]
        reserved_source = row["source_id"] in source_set if row["source_id"] else None
        row["subject_split"] = "holdout_subject" if reserved_subject else "development_subject"
        row["source_split"] = ("unassigned_unknown_source" if reserved_source is None else
                               "holdout_source" if reserved_source else "development_source")
        row["evaluation_partition"] = ("unassigned_unknown_source" if reserved_source is None else
            "holdout_subject_and_source" if reserved_subject and reserved_source else
            "holdout_subject" if reserved_subject else "holdout_source" if reserved_source else "fit_candidate")
    return dict(seed=seed, reserved_fraction_requested=.2, rounding="ceil of group count; actual counts reported",
                algorithm="ascending SHA256(seed|namespace|group_id), independent of outcomes and row order",
                subject_grouping="task-qualified pseudonymous subject ID; observed task subject numbers are disjoint",
                source_grouping="class/source stem, globally shared across tasks and all noise variants",
                heldout_subjects=subjects, heldout_sources=sources,
                subject_group_counts={task:len({r['subject_id'] for r in rows if r['task']==task}) for task in TASK_CLASSES},
                source_group_count=len({r['source_id'] for r in rows if r['source_id']}),
                partition_trial_counts=dict(Counter(r["evaluation_partition"] for r in rows)))


def audit_repository(repo_path, inventory_root, output_dir, *, expected_commit=PINNED_ANALYSIS_COMMIT, seed=0):
    repo, output = Path(repo_path).resolve(), Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError("Never overwrite a human behavioral audit")
    repository, blobs = _git_metadata(repo, expected_commit)
    evidence = _source_evidence(repo, blobs)
    index, vision = vision_index(inventory_root)
    rows, result_files, metadata_files, metadata_cache = [], [], {}, {}
    excluded = [dict(path=name, reason="training, info or stimulus session container; not a main result table")
                for name in blobs if name.startswith("data/") and name.endswith(".mat") and "_block_" not in name]
    discovered = sorted(name for name in blobs if re.search(r"data/(3|4)-class/.+/_?\d+(?:_4-class)?_block_\d+\.mat$", name))
    if not discovered:
        raise ValueError("Pinned repository has no recognized main result MAT files")
    unavailable = []
    for relative in discovered:
        path = repo / relative
        task = "3class" if "/3-class/" in relative else "4class"
        match = re.search(r"(?P<subject>\d+)(?:_4-class)?_block_(?P<block>\d+)\.mat$", relative)
        subject, block = int(match["subject"]), int(match["block"])
        if not path.is_file():
            unavailable.append(dict(path=relative, reason="not present in sparse checkout"))
            continue
        payload = path.read_bytes()
        blob = hashlib.sha1(b"blob "+str(len(payload)).encode()+b"\0"+payload).hexdigest()
        if blob != blobs[relative]:
            raise ValueError("Historical result bytes differ from their pinned Git blob")
        loaded = loadmat(path, simplify_cells=True, variable_names=["data"])
        data = loaded.get("data")
        if not isinstance(data, dict):
            unavailable.append(dict(path=relative, reason="MAT data struct absent or unsupported"))
            continue
        vectors = {key:_vector(data,key) for key in ("block_labels","presentedLabels","responses","confidences","reactionTimes","decisionTimes","trialOrder")}
        n = max(map(len, vectors.values()), default=0)
        meta, meta_provenance, meta_flags = _metadata(repo, task, subject, block, path.parent, metadata_cache)
        # A complete source-order label sequence must agree before any names in
        # that block are accepted. Coincidentally matching class labels do not
        # rescue individual rows from a globally inconsistent permutation.
        source_labels = vectors['block_labels']
        sequence_agrees = (len(meta)==len(source_labels) and len(meta)>0 and
                            all(number(m['label_task'])==number(v) for m,v in zip(meta,source_labels)))
        if not sequence_agrees:
            meta_flags = [*meta_flags, 'metadata_block_sequence_inconsistent']
        if meta_provenance.get("path"):
            metadata_files[meta_provenance["path"]] = meta_provenance
        record = dict(path=relative, sha256=sha256(path), git_blob_sha1=blob, task=task,
                      subject_number=subject, block=block, rows=n,
                      vector_lengths={key:len(value) for key,value in vectors.items()},
                      schema_fields=sorted(data), metadata=meta_provenance,
                      metadata_rows=len(meta), full_metadata_label_sequence_agrees=sequence_agrees,
                      recorded_subject_number=number(data.get('subID')), recorded_block=number(data.get('block')),
                      historical_capture_commit="unknown", missing_values_retained=True)
        result_files.append(record)
        order = vectors["trialOrder"]
        numeric_order = [number(v) for v in order]
        order_known = (len(order)==n and all(v is not None and v==int(v) for v in numeric_order)
                       and sorted(numeric_order)==list(range(1,n+1)))
        order_provenance = "explicit_trialOrder" if order_known else "source_identity_order; field absent" if not order else "invalid_trialOrder"
        for trial in range(n):
            flags = ["historical_capture_commit_unknown", *meta_flags]
            if number(data.get('subID'))!=subject:flags.append('subject_number_disagrees_with_filename')
            if number(data.get('block'))!=block:flags.append('block_number_disagrees_with_filename')
            if 'classCount' in data and number(data['classCount'])!=len(TASK_CLASSES[task]):flags.append('class_count_disagrees_with_task')
            if 'categories' in data and tuple(text(v) for v in np.asarray(data['categories']).reshape(-1))!=TASK_CLASSES[task]:flags.append('recorded_category_order_disagrees')
            if not order:
                flags.append("trial_order_field_absent_identity_from_inspected_source")
            elif not order_known:
                flags.append("invalid_trial_order")
            stimulus_index = int(order[trial])-1 if order_known else trial
            source_meta = _item(meta, stimulus_index)
            if source_meta is None:
                source_meta = dict(image_name=None, noise_code=None, label_task=None, worksheet_row=None)
                flags.append("image_metadata_missing_for_trial")
            parsed = parse_stimulus_name(source_meta["image_name"]) if source_meta["image_name"] else dict(image_name=None,source_id=None,class_name=None,noise_level=None,parse_status="missing_image_name")
            if not parsed["source_id"]:
                flags.append(parsed["parse_status"])
            source_label = _item(vectors["block_labels"], stimulus_index)
            presented = _item(vectors["presentedLabels"], trial)
            label = presented if presented is not None else source_label
            true_task, true_class, true_vision = category(label,task)
            response_raw = _item(vectors["responses"],trial)
            choice_task, choice_class, choice_vision = category(response_raw,task)
            if true_task is None:flags.append("missing_or_invalid_true_label")
            if choice_task is None:flags.append("missing_or_invalid_choice")
            if presented is not None and number(source_label)!=number(presented):flags.append("presented_label_order_disagreement")
            if source_meta["label_task"] is not None and number(source_meta["label_task"])!=number(source_label):flags.append("metadata_label_order_disagreement")
            if parsed["class_name"] and parsed["class_name"]!=true_class:flags.append("image_class_label_disagreement")
            reaction, decision, confidence = [number(_item(vectors[key],trial)) for key in ("reactionTimes","decisionTimes","confidences")]
            if reaction is None or reaction < 0:flags.append("missing_or_invalid_reaction_time")
            if decision is None or decision < 0:flags.append("missing_or_invalid_decision_time")
            if reaction is not None and decision is not None and reaction < decision:flags.append("reaction_precedes_cursor_departure")
            if confidence is None or not 0<=confidence<=100:flags.append("missing_or_invalid_confidence")
            matches = index.get((task,parsed["source_id"],parsed["noise_level"]),[]) if parsed["source_id"] else []
            if not matches: flags.append("unmatched_vision_stimulus")
            if len(matches)>1:flags.append("ambiguous_vision_stimulus")
            matched = matches[0] if len(matches)==1 else {}
            if matched and (matched["class_name"]!=true_class or matched["label"]!=true_vision):flags.append("vision_label_disagreement")
            clean_matches = index.get((task,parsed["source_id"],0.0),[]) if parsed["source_id"] else []
            clean = clean_matches[0] if len(clean_matches)==1 else {}
            caveats = {"historical_capture_commit_unknown","trial_order_field_absent_identity_from_inspected_source",
                       "metadata_sources_disagree_session_selected"}
            invalid = [flag for flag in flags if flag not in caveats]
            rows.append(dict(trial_id=f"{task}:subject{subject}:block{block}:trial{trial+1}", task=task,
                subject_id=f"{task}:subject{subject}", subject_number=subject, block=block, trial_in_block=trial+1,
                response_mode=text(data['responseMode']) if 'responseMode' in data else None,
                stimulus_index_in_block=stimulus_index+1, trial_order_provenance=order_provenance,
                source_file=relative, source_image_name=parsed["image_name"], source_id=parsed["source_id"],
                stimulus_id=None if not parsed["source_id"] else f"{task}:{parsed['source_id']}:noise={parsed['noise_level']:.6f}",
                class_name=true_class, true_label_task=true_task, true_label_vision=true_vision,
                noise_level=parsed["noise_level"], metadata_noise_code=source_meta["noise_code"],
                choice_class=choice_class, choice_task=choice_task, choice_vision=choice_vision,
                choice_raw=number(response_raw), correct=None if true_task is None or choice_task is None else true_task==choice_task,
                decision_time_s=decision, reaction_time_s=reaction, confidence_0_100=confidence,
                vision_match_status="matched" if len(matches)==1 else "ambiguous" if matches else "unmatched",
                vision_split=matched.get("split"), vision_sample_index=matched.get("sample_index"),
                vision_relative_path=matched.get("relative_path"), metadata_file=meta_provenance.get("path"),
                vision_clean_companion_status="matched" if len(clean_matches)==1 else "ambiguous" if clean_matches else "unmatched",
                vision_clean_source_split=clean.get('split'),vision_clean_source_index=clean.get('sample_index'),
                vision_clean_relative_path=clean.get('relative_path'),
                alternate_metadata_file=meta_provenance.get('alternative_worksheet',{}).get('path'),
                metadata_source_conflict=bool(meta_provenance.get('alternative_worksheet',{}).get('conflicting_rows',0)),
                metadata_row=source_meta.get("worksheet_row"), historical_capture_commit=None,
                observation_values_valid=not invalid, flags=flags))
    reservations = assign_reservations(rows,seed)
    stimulus_matches = {}
    for row in rows:
        key = (row['task'],row['source_id'],row['noise_level'])
        if key not in stimulus_matches:
            stimulus_matches[key] = {name:row[name] for name in ('task','stimulus_id','source_id','class_name','noise_level',
                'vision_match_status','vision_split','vision_sample_index','vision_relative_path',
                'vision_clean_companion_status','vision_clean_source_split','vision_clean_source_index','vision_clean_relative_path','source_split')}
            stimulus_matches[key]['human_trial_count'] = 0
        stimulus_matches[key]['human_trial_count'] += 1
    stimulus_manifest = [value for key,value in sorted(stimulus_matches.items(),key=lambda item:str(item[0]))]
    metadata_conflicts = []
    for item in result_files:
        alternative = item['metadata'].get('alternative_worksheet',{})
        if alternative.get('conflicting_rows'):
            metadata_conflicts.append(dict(task=item['task'],subject_number=item['subject_number'],block=item['block'],
                selected_session=item['metadata']['path'],alternative_worksheet=alternative['path'],
                conflicting_rows=alternative['conflicting_rows'],full_block_labels_verified=item['full_metadata_label_sequence_agrees']))
    duplicate_worksheets = defaultdict(list)
    for relative,blob in blobs.items():
        if relative.endswith('_metadata_table.xlsx'):
            duplicate_worksheets[blob].append(relative)
    duplicate_worksheets = [dict(git_blob_sha1=blob,paths=paths) for blob,paths in duplicate_worksheets.items() if len(paths)>1]
    # Bind chosen metadata and conflicting alternatives to their exact blobs too.
    for metadata in metadata_files.values():
        for specification in [metadata,metadata.get('alternative_worksheet',{})]:
            relative=specification.get('path')
            if relative:
                payload=(repo/relative).read_bytes()
                blob=hashlib.sha1(b'blob '+str(len(payload)).encode()+b'\0'+payload).hexdigest()
                if blob!=blobs[relative]:raise ValueError('Historical stimulus metadata differs from its pinned Git blob')
                specification['git_blob_sha1']=blob
    output.mkdir(parents=True)
    (output/"trials.json").write_text(json.dumps(rows,allow_nan=False,separators=(",",":")),encoding="utf-8")
    (output/"stimulus_match_manifest.json").write_text(json.dumps(dict(schema='human_vision_stimulus_matches_v1',
        match_basis='canonical source ID, explicit filename noise fraction and class; pixel equality is not asserted',
        human_clean_trials_available=any(r['noise_level']==0.0 for r in rows),stimuli=stimulus_manifest),indent=2,allow_nan=False),encoding='utf-8')
    fields=list(rows[0]) if rows else ["trial_id","task","subject_id","source_id"]
    with (output/"trials.csv").open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for row in rows:writer.writerow({**row,"flags":"|".join(row["flags"])})
    (output/"split_manifest.json").write_text(json.dumps(reservations,indent=2),encoding="utf-8")
    report=dict(schema="human_behavior_audit_v1",status="complete_with_limitations" if not unavailable else "incomplete_source_access",
        created_at=datetime.now(timezone.utc).isoformat(),repository=repository,source_repo=str(repo),source_evidence=evidence,
        source_files=result_files,metadata_files=list(metadata_files.values()),excluded_mat_files=excluded,
        metadata_source_conflicts=metadata_conflicts,identical_metadata_worksheet_groups=duplicate_worksheets,
        inaccessible_or_unsupported_main_results=unavailable,vision_sample_manifests=vision,
        class_mapping={task:dict(task_one_based=list(TASK_CLASSES[task]),vision_zero_based=list(VISION_CLASSES[task])) for task in TASK_CLASSES},
        rows_total=len(rows),subjects={task:sorted({r['subject_number'] for r in rows if r['task']==task}) for task in TASK_CLASSES},
        unique_human_stimuli=len(stimulus_manifest),
        stimulus_match_basis='source ID plus explicit filename corruption fraction and class; human-session and Vision pixel arrays were not compared',
        clean_companion_matches=sum(r['vision_clean_companion_status']=='matched' for r in rows),
        counts_by_task={task:dict(trials=sum(r['task']==task for r in rows),matched=sum(r['task']==task and r['vision_match_status']=='matched' for r in rows),
            valid_observations=sum(r['task']==task and r['observation_values_valid'] for r in rows),
            noise_levels=sorted({r['noise_level'] for r in rows if r['task']==task and r['noise_level'] is not None})) for task in TASK_CLASSES},
        flags=dict(Counter(flag for row in rows for flag in row['flags'])),split=reservations,
        limitations=["The historical acquisition commit is absent from all inspected result MAT schemas; the pinned analysis commit is current audit evidence only.",
            "Times are source-defined seconds from a post-mask cursor-response timer, not image-onset RT or pure neural decision time.",
            "Reaction minus decision time is not computed or labeled as nondecision time.",
            "Missing, invalid, ambiguous and unmatched trials remain in the table; exclusions are explicit flags.",
            "Only existing main-result MATs are outcomes; training, subject-info and session containers are not additional observations.",
            "All stimulus matches bind source IDs/noise metadata; pixel-for-pixel identity or identical random corruption masks is not established.",
            "No SNN, Wang model, confidence mapping or human parameters were fitted."],
        outputs={name:dict(path=str(output/name),sha256=sha256(output/name)) for name in ('trials.json','trials.csv','split_manifest.json','stimulus_match_manifest.json')},
        package_source_sha256=sha256(__file__),confidence_normalization="none; native task 0–100 values retained",time_conversion="none; seconds defined by GetSecs differences")
    (output/"audit.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    lines=["Human behavioral trial audit",f"Pinned analysis commit: {repository['pinned_commit']}",f"Retained rows: {len(rows)}", ""]
    for task,counts in report['counts_by_task'].items():
        lines.append(f"{task}: {counts['trials']} trials; {len(report['subjects'][task])} subjects; {counts['matched']} exact Vision matches; {counts['valid_observations']} valid observations.")
        lines.append("  Explicit filename noise fractions: "+str(counts['noise_levels']))
    if metadata_conflicts:
        lines.extend(['','Conflicting metadata sources (no outcome values changed):'])
        for conflict in metadata_conflicts:
            lines.append(f"  {conflict['task']} subject {conflict['subject_number']} block {conflict['block']}: {conflict['conflicting_rows']} worksheet/session-name conflicts; session names selected, full block-label sequence verified={conflict['full_block_labels_verified']}.")
        for duplicate in duplicate_worksheets:
            lines.append('  Exact duplicate worksheets: '+', '.join(duplicate['paths']))
    lines.extend(["","RT: post-mask response timer → valid confidence-arc click; DT: same timer → first cursor departure.",
                  "Both remain in source-defined seconds. Confidence remains its native angular 0–100 scale.",
                  "Historical task commits are unknown. Inspect audit.json flags and per-trial flags before any fit.",
                  "No trials were silently dropped. No human/model fitting occurred."])
    (output/"report.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return report
