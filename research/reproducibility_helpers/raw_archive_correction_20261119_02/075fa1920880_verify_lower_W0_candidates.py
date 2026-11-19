"""Verify saved native-bank bindings and score replay; no simulation or fitting."""
from pathlib import Path
import collections,hashlib,json,statistics,time

OUT=Path(__file__).resolve().parent
O=OUT.parent
I=Path(str(O)+'_independent')

def pin(path):
    path=Path(path).resolve();raw=path.read_bytes()
    return dict(path=str(path),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))

def read(path):return json.loads(Path(path).read_bytes())

def checked(value):
    assert pin(value['path'])['sha256']==value['sha256'],value['path']
    return read(value['path'])

def main():
    started=time.process_time();target=read(O/'4class/target.json');result=[]
    cases=[
        ('lowest_complete_R1',I/'actual_W0_post_R3_GP_R1_review_01.json',
         O/'W0_post_R3_GP_retry_finalizer_01/advance_01/scores/96520269f18530e3e8ffc85f459d0d3627c71045aaf5c200a668955b4412f00b.json',[0]),
        ('lowest_complete_R3',I/'actual_W0_jointLP02_intrinsic_R3_02_review.json',
         O/'W0n3h/4class/intrinsic_advance_01/scores/fe2543571a196a2dd26885c17df0c3cd83a56a19c1640dd1e402651b80b48536.json',[0,1,2])]
    for label,review_path,score_path,repeats in cases:
        review=read(review_path);assert review['status']=='passed' and not review['accepted']
        bank=checked(review['verified_bank']);assert bank['status']=='independently_verified_native_bank'
        source=bank['source_identity'];assert source['task']=='4class' and source['phase']=='all' and source['full_images']==720
        record=bank['records'][1];assert record['task']=='4class' and record['repeat_ids']==repeats and record['native_controls_eligible'] is True
        assert record['selected_head_sha256']==source['selected_head_sha256']=='85864481a13db182f66e40c4bc2fc8d4ef73a1cae2274e491c301e97e5ea591d'
        assert record['class_gain_spec']['multipliers']==[1.,1.,1.,1.] and not record['class_gain_spec']['image_or_noise_normalization']
        validation=checked(record['native_validation'])
        bits=('kinetic_and_dual_gpu_replay_passed','runtime_schedule_and_parameters_verified',
              'strict_25_hz_redecoded','seed_slot_and_full_coverage_verified','baseline_selected_replay_passed')
        assert all(validation[key] is True for key in bits)
        assert validation['intrinsic_parameters']==record['intrinsic_parameters']
        rows=checked(record['endpoints'])
        assert len(rows)==720*len(repeats)
        assert len({(r['repeat'],r['index']) for r in rows})==len(rows)
        assert {(r['repeat'],r['index']) for r in rows}=={(rep,img) for rep in repeats for img in target['image_ids']}
        by_image=collections.defaultdict(set);groups=collections.defaultdict(list)
        for r in rows:
            assert target['image_metadata'][str(r['index'])]==[r['source_id'],r['noise_level'],r['label']]
            assert r['total_neurons']==4000 and r['geometry_sha256']==source['geometry_sha256']
            assert r['native_protocol_sha256']==source['protocol_sha256']
            assert r['geometry_sha256']==record['geometry_sha256'] and r['native_protocol_sha256']==record['protocol_sha256']
            by_image[r['index']].add((r['native_seed'],r['slot']))
            assert (r['choice']>=0)+int(r['tie'])+int(r['timeout'])==1
            groups[r['noise_level'],r['label']].append(r)
        assert all(len(streams)==len(repeats) for streams in by_image.values())
        score=read(score_path);assert score['actual_native_objective'] and score['complete_coverage'] and score['repeats']==repeats
        assert score['target_sha256']==record['filtered_target_sha256']==target['target_sha256']
        actual=[]
        for cell in target['cells']:
            part=groups[cell['noise_level'],cell['label']];assert len(part)==36*len(repeats)
            native_accuracy=statistics.fmean(r['choice']==cell['label'] for r in part)
            native_DT=statistics.fmean(r['L_s']+score['DT_offset_s'] for r in part if r['choice']>=0)
            actual.append((abs(native_accuracy-cell['choice'][cell['label']]),abs(native_DT-cell['DT'])))
        accuracy=statistics.fmean(x[0] for x in actual);dt=statistics.fmean(x[1] for x in actual)
        J=max(accuracy/target['margins']['accuracy'],dt/target['margins']['DT'])
        assert abs(accuracy-score['metrics']['accuracy_mae'])<1e-12 and abs(dt-score['metrics']['DT_mean_mae_s'])<1e-12
        assert abs(J-score['objective']['J'])<1e-12
        saved_records=review['records'] if 'records' in review else review['scientific']['records']
        saved=saved_records[1]
        assert abs(accuracy-saved['metrics']['accuracy_mae'])<1e-12 and abs(J-saved['J'])<1e-12
        scientific=review.get('scientific',review)
        failures=review.get('failed_guards')
        if failures is None:
            failures=[key for key,v in scientific['aggregate_guard_deltas'].items() if v>0]
        result.append(dict(label=label,independent_review=pin(review_path),verified_bank=review['verified_bank'],
            score=pin(score_path),endpoints=record['endpoints'],native_validation=record['native_validation'],
            target=pin(O/'4class/target.json'),source_identity=source,
            intrinsic_parameters=record['intrinsic_parameters'],class_gain_spec=record['class_gain_spec'],
            actual_native_paths=len(rows),repeat_ids=repeats,full_images=720,full_coverage=True,
            distinct_seed_slot_streams_per_image=len(repeats),unique_master_seeds=sorted({r['native_seed'] for r in rows}),
            R3_is_rotated_slots_under_one_seed_not_three_independent_master_seeds=(len(repeats)==3),
            raw_choice_decoder_not_fitted=True,probabilistic_readout=False,source_input_synthetic=False,
            archived_selected_reference_replay_exact=True,strict_native_validation_bits={key:validation[key] for key in bits},
            native_controls_eligible=True,scalar_raw_score_reconstruction=dict(accuracy_MAE=accuracy,DT_MAE_s=dt,J=J),
            saved_metrics=score['metrics'],failed_guards=failures,HH_components_passed=False,
            R3_or_R10_promotion_qualified=False,accepted=False,
            raw_arrays_not_replayed_again_here=True,previous_independent_replay_attestation_checked_byte_exact=True))
    audit=read(OUT/'report.json')
    diagnostic=[r for r in audit['admitted'] if any(x in ('R3_scores','R3_repeat_scores') for x in Path(r['source']['path']).parts)]
    whole=[r for r in audit['admitted'] if r not in diagnostic]
    report=dict(schema='saved_lower_W0_native_candidate_proof_recheck_v1',status='passed',source=pin(__file__),
        results=result,all_admitted_native_score_payloads=len(audit['admitted']),
        per_repeat_diagnostic_score_payloads=len(diagnostic),
        admitted_non_slice_score_payloads=len(whole),non_slice_task_counts=dict(collections.Counter(r['task'] for r in whole)),
        non_slice_candidates=[{key:r[key] for key in ('source','task','repeats','same_filtered_human_accuracy_MAE','J')} for r in whole],
        no_new_fits=True,no_new_native_runs=True,no_API=True,goal_remains_paused=True,accepted=False,
        CPU_seconds=time.process_time()-started)
    (OUT/'verified_W0_candidate_proofs.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(json.dumps(dict(report=pin(OUT/'verified_W0_candidate_proofs.json'),non_slice=len(whole),diagnostic=len(diagnostic),
                        verified=[dict(label=r['label'],accuracy_MAE=r['scalar_raw_score_reconstruction']['accuracy_MAE'],failed_guards=r['failed_guards']) for r in result])))

if __name__=='__main__':main()
