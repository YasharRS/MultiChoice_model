"""Independently reconstruct full native scores directly from pinned raw endpoints."""
from pathlib import Path
import json, hashlib, math, statistics, collections, os, time, sys, traceback

for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
O=Path(r'C:\Users\YRS\Documents\ChatGPT\Multi alternative decision making project\output\filtered_wang_fit_20261118_01')
R=Path(r'C:\Users\YRS\Documents\ChatGPT\Multi Alternative Decision-Making\Multichoice_goal38_restart')
OUT=O/'best_raw_archive_direct_bank_review_02'
CURRENT_PROTOCOL='5acc69aa48f031a2f8601f5b62a827df1e32d609c15324c80e22a8ff8450b65f'
sys.path.insert(0,str(R));sys.dont_write_bytecode=True


def physical(p):
    p=str(Path(p).absolute())
    return Path(p if p.startswith('\\\\?\\') else '\\\\?\\'+p)


def pin(path):
    p=Path(path);raw=physical(p).read_bytes()
    return dict(path=str(p),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))


def checked(ref):
    raw=physical(ref['path']).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==ref['sha256'], 'SHA mismatch '+ref['path']
    try:return json.loads(raw)
    except json.JSONDecodeError:return [json.loads(line) for line in raw.splitlines() if line.strip()]


def jsd(a,b):
    c=[(x+y)/2 for x,y in zip(a,b)]
    return .5*sum(x*math.log2(x/m) if x else 0 for x,m in zip(a,c))+.5*sum(y*math.log2(y/m) if y else 0 for y,m in zip(b,c))


def score(rows,target,offset):
    k=len(target['classes']);by=collections.defaultdict(list)
    for row in rows:by[row['noise_level'],row['label']].append(row)
    models=[];human=[];acc=[];dt=[];divergence=[]
    for cell in target['cells']:
        part=by[cell['noise_level'],cell['label']]
        counts=[0]*(k+2);valid=[]
        for row in part:
            c=row['choice'];assert type(c) is int and -1<=c<k
            assert type(row['tie']) is bool and type(row['timeout']) is bool
            assert (int(c>=0)+int(row['tie'])+int(row['timeout']))==1
            counts[c if c>=0 else k if row['tie'] else k+1]+=1
            if c>=0:
                assert math.isfinite(row['L_s']) and math.isfinite(row['gap_hz']) and row['gap_hz']>=0
                valid.append(row['L_s']+offset)
        assert valid
        p=[n/len(part) for n in counts];models.append(p);human.append(cell['choice'])
        acc.append(abs(p[cell['label']]-cell['choice'][cell['label']]))
        dt.append(abs(statistics.fmean(valid)-cell['DT']));divergence.append(jsd(p,cell['choice']))
    am=statistics.fmean(acc);dm=statistics.fmean(dt)
    return dict(accuracy_mae=am,DT_mean_mae_s=dm,
        choice_jsd=statistics.fmean(divergence),
        max_response_bias=max(abs(statistics.fmean(p[j] for p in models)-statistics.fmean(p[j] for p in human)) for j in range(k)),
        tie_fraction=sum(r['tie'] for r in rows)/len(rows),timeout_fraction=sum(r['timeout'] for r in rows)/len(rows),
        J=max(am/target['margins']['accuracy'],dm/target['margins']['DT']))


def main():
    cpu=time.process_time();wall=time.monotonic()
    from tools.monitor_intrinsic_filtered_wang import numerical_slot
    from tools.kaggle_parallel_vision import state_lock
    with numerical_slot(state_lock,R.parent/'work/native_intrinsic_observer_coordination'):
        census_ref=pin(O/'best_raw_archive_audit_01/native_banks.json');census=checked(census_ref)
        targets={t:checked(pin(O/t/'target.json')) for t in ('3class','4class')}
        baseline={t:checked(pin(O/t/'baseline_score.json')) for t in targets}
        output=[];skipped=[];unresolved=[];unsupported=[];aliases=collections.defaultdict(list);seen={};bank_count=0
        for entry in census:
            bref=dict(path=entry['path'],sha256=entry['sha256'])
            try:
                bank=checked(bref);bank_count+=1
                if bank.get('status') not in ('verified','independently_verified_native_bank'):
                    skipped.append(dict(bank=bref,reason='bank status not technically verified',status=bank.get('status')));continue
                if isinstance(bank.get('records'),list):records=bank['records']
                elif bank.get('endpoints'):records=[bank]
                else:
                    unsupported.append(dict(bank=bref,schema=bank.get('schema'),reason='no direct endpoint pin/records; separately audited legacy schema'));continue
                for index,record in enumerate(records):
                    identity=dict(bank=bref,record_index=index,id=record.get('id',record.get('role')))
                    task=record.get('task',bank.get('task',bank.get('source_identity',{}).get('task')))
                    if task not in targets:
                        unresolved.append(dict(**identity,reason='no bound task identity'));continue
                    eligible=record.get('native_controls_eligible',bank.get('native_controls_eligible'))
                    if eligible is False:
                        skipped.append(dict(**identity,reason='native controls explicitly ineligible'));continue
                    if eligible is not True:
                        vp=record.get('native_validation')
                        if not vp:
                            if bref['sha256']=='7f6959fad1377537653d61367a85285d11422ff21ad9f7c8f5f4338fbc2332c1':
                                proof_ref=pin(O/'W0_CowRest_native_independent_review_01/report.json')
                                proof=checked(proof_ref)
                                assert proof['status']=='passed' and proof['verified_bank']['sha256']==bref['sha256']
                                val=dict(actual_native_execution=True,synthetic=False,fantasy=False)
                                identity['explicit_independent_bank_attestation']=proof_ref
                            else:
                                unresolved.append(dict(**identity,reason='no native eligibility/validation pin'));continue
                        else:val=checked(vp)
                        if not (val.get('actual_native_execution') is True and val.get('synthetic') is False and val.get('fantasy') is False):
                            unresolved.append(dict(**identity,reason='native validation does not explicitly attest actual non-synthetic execution'));continue
                    if not isinstance(record.get('endpoints'),dict):
                        unresolved.append(dict(**identity,reason='no pinned raw endpoints'));continue
                    ep=record['endpoints'];target=targets[task];n=target['images'];k=len(target['classes'])
                    if ep['sha256'] in seen:
                        aliases[ep['sha256']].append(identity);continue
                    rows=checked(ep)
                    if not isinstance(rows,list):raise ValueError('endpoints not a row list')
                    reps=record.get('repeat_ids',bank.get('repeat_ids'))
                    inferred_reps=sorted(set(r['repeat'] for r in rows))
                    if reps is not None and sorted(reps)!=inferred_reps:
                        skipped.append(dict(**identity,reason='declared repeats do not match raw rows'));continue
                    reps=inferred_reps
                    wanted={(i,r) for i in range(n) for r in reps}
                    if len(rows)!=n*len(reps) or {(r['index'],r['repeat']) for r in rows}!=wanted:
                        skipped.append(dict(**identity,reason='partial image/repeat grid',rows=len(rows),task=task,repeats=reps));continue
                    assert all(target['image_metadata'][str(r['index'])]==[r['source_id'],r['noise_level'],r['label']] for r in rows)
                    protocols={r.get('native_protocol_sha256') for r in rows};geometry={r.get('geometry_sha256') for r in rows}
                    neurons={r.get('total_neurons') for r in rows}
                    assert len(protocols)==len(geometry)==len(neurons)==1
                    current=(protocols=={CURRENT_PROTOCOL} and neurons=={k*1000})
                    if not current:
                        unsupported.append(dict(**identity,reason='different physical protocol; no common DT cost assigned',task=task,
                           protocols=list(protocols),neurons=list(neurons)));continue
                    if record.get('protocol_sha256'):assert record['protocol_sha256']==CURRENT_PROTOCOL
                    if record.get('geometry_sha256'):assert geometry=={record['geometry_sha256']}
                    streams_by_image=collections.defaultdict(set)
                    for r in rows:streams_by_image[r['index']].add((r['native_seed'],r['slot']))
                    assert all(len(streams)==len(reps) for streams in streams_by_image.values()), 'Repeated image uses duplicate neural seed/slot stream'
                    counts=collections.Counter((r['noise_level'],r['label']) for r in rows)
                    assert set(counts.values())=={36*len(reps)}
                    value=score(rows,target,baseline[task]['DT_offset_s'])
                    rec=dict(**identity,task=task,schema=bank['schema'],endpoints=ep,repeat_ids=reps,raw_native_paths=len(rows),
                        protocol_sha256=CURRENT_PROTOCOL,geometry_sha256=next(iter(geometry)),neurons=k*1000,
                        input_head_sha256=record.get('working_head_sha256',record.get('selected_head_sha256',record.get('input_identity_sha256'))),
                        intrinsic_parameters=record.get('intrinsic_parameters',record.get('parameters',record.get('physical_parameters'))),
                        class_gain_spec=record.get('class_gain_spec'),DT_offset_s=baseline[task]['DT_offset_s'],
                        original_neutral_guard_deltas={m:value[m]-baseline[task]['metrics'][m] for m in baseline[task]['metrics'] if m in value},
                        metrics=value,complete_raw_coverage_rebuilt=True,distinct_registered_seed_slot_streams_per_image=True,
                        actual_technical_eligibility=True,new_fits=0)
                    output.append(rec);seen[ep['sha256']]=rec;aliases[ep['sha256']].append(identity)
            except (ValueError,TypeError,KeyError,AssertionError,OSError) as exc:
                unresolved.append(dict(bank=bref,error=repr(exc), traceback=traceback.format_exc()))
        output.sort(key=lambda r:(r['task'],r['metrics']['J']))
        for row in output:row['same_endpoint_payload_bindings']=aliases[row['endpoints']['sha256']]
        minima={}
        for task in targets:
            subset=[r for r in output if r['task']==task]
            minima[task]={}
            for key,predicate in [('all_measured',lambda r:True),('R1',lambda r:len(r['repeat_ids'])==1),('at_least_R3',lambda r:len(r['repeat_ids'])>=3),('at_least_R10',lambda r:len(r['repeat_ids'])>=10)]:
                items=[r for r in subset if predicate(r)]
                minima[task][key]=min(items,key=lambda r:r['metrics']['J']) if items else None
        report=dict(schema='direct_pinned_native_endpoint_archive_rank_audit_v1',source=pin(__file__),bank_census=census_ref,
            total_bank_files_checked=bank_count,eligible_unique_full_current_protocol_endpoint_sets=len(output),
            rankings=output,minima=minima,skipped=skipped,unresolved=unresolved,unsupported_legacy_or_other_protocol=unsupported,
            scope='Current N3000/4000 strict25Hz/500ms physical protocol only. Original full repeat grid retained; no selected favorable R3/R10 slices.',
            proof_note='Bank/endpoint hashes and per-image physical metadata independently replayed. Native eligibility preserved from verified collector/validation; no fresh CUDA or array audit rerun.',
            no_new_fit=True,no_new_native_run=True,no_API=True,goal_remains_paused=True,accepted=False,
            process_CPU_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-wall)
        (OUT/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf8')
        print(json.dumps(dict(bank_files=bank_count,admitted=len(output),skipped=len(skipped),unresolved=len(unresolved),unsupported=len(unsupported),
            minima={t:{k:None if v is None else dict(metrics=v['metrics'],repeat_ids=v['repeat_ids'],bank=v['bank'],record_index=v['record_index']) for k,v in ms.items()} for t,ms in minima.items()})))


if __name__=='__main__':main()
