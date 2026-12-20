"""Lock one prospective baseline from verified outer-TRAIN nominations.

The family was selected adaptively using prior internal validation. Within the
family, this rule uses nomination frequency, not held-out scores. The result is
a prospective control baseline, not a newly validated single final model.
"""
from pathlib import Path
from collections import Counter
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha
from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule


def lock(review_path,fit_path,output):
    review_path,fit_path,output=map(lambda p:Path(p).resolve(),(review_path,fit_path,output))
    if output.exists():raise FileExistsError('Keep every prospective baseline lock')
    review,fit=read(review_path),read(fit_path);binding=fit['binding'];bank_path=Path(binding['bank']);bank=read(bank_path)
    if (review.get('status')!='verified' or fit.get('status')!='complete'
            or review['proof']['fit_result_sha256']!=sha(fit_path)
            or review['proof']['bank_sha256']!=sha(bank_path)
            or binding['bank_sha256']!=sha(bank_path) or len(fit['folds'])!=10
            or len(review['selections'])!=10 or review['native_repeats_per_image']!=1):
        raise ValueError('One unchanged independently reviewed complete internal fit required')
    nominations=[];seen=set()
    for r in fit['folds']:
        key=(r['grouping'],r['fold']);folder=fit_path.parent/(r['grouping']+'_'+str(r['fold']))
        selection=read(folder/'selection.json')
        if key in seen or r['status']!='converged' or sha(folder/'selection.json')!=r['selection_sha256']:
            raise ValueError('Missing/changed/duplicated outer-TRAIN nomination')
        seen.add(key);n=next(s for s in review['selections'] if (s['grouping'],s['fold'])==key)
        chosen=r['models']['selected']
        if (selection['selected_id']!=n['id'] or selection['selected_view']!=chosen['view']
                or selection['selected_confidence']!=chosen['confidence']
                or chosen['view_spec']!=bank['views'][chosen['view']]):
            raise ValueError('Independent review and training nomination differ')
        nominations.append(dict(id=selection['selected_id'],view=chosen['view'],confidence=chosen['confidence'],
            grouping=r['grouping'],fold=r['fold'],selection_sha256=sha(folder/'selection.json')))
    if seen!={(g,f) for g in ('source','subject') for f in range(5)}:
        raise ValueError('Exactly five source and five subject TRAIN nominations required')
    counts=Counter(n['id'] for n in nominations)
    def complexity(identifier):
        n=next(n for n in nominations if n['id']==identifier);v=bank['views'][n['view']];s=v['setting']
        return (s['gain'],s['window_ms'],v.get('dwell_ms',0),v.get('threshold_hz',0),identifier)
    selected=min(counts,key=lambda key:(-counts[key],complexity(key)))
    n=next(n for n in nominations if n['id']==selected);view=bank['views'][n['view']]
    component=bank['components'][view['physical_candidate']];jobs_path=Path(component['jobs_manifest'])
    if sha(jobs_path)!=component['jobs_manifest_sha256']:raise ValueError('Actual native source manifest changed')
    job=next(j for j in read(jobs_path)['jobs'] if j['kernel_slug']==component['ref'])
    origin=Path(job['evidence_origin_manifest'])
    if sha(origin)!=job['evidence_origin_manifest_sha256']:raise ValueError('Frozen SNN evidence origin changed')
    capsule=FrozenCaseEvidenceCapsule(origin.parent,sha(origin),bank['task'],job['expected_checkpoint_sha256'][bank['task']])
    if (capsule.manifest['identity']!=component['snn_case_identity']
            or capsule.cases[view['setting']['evidence_case']]['mapping_sha256']!=view['setting']['mapping_sha256']):
        raise ValueError('Selected SNN and spike-derived mapping differ')
    physical=read(bank['physical_rows'])[view['physical_candidate']]
    sources=sorted({r['source_id'] for r in physical if r['noise_level']>0})
    if len(sources)!=10*int(bank['task'][0]):raise ValueError('Ten development sources/class required')
    result=dict(schema='locked_modal_verified_case_baseline_v1',status='locked_for_prospective_input_controls',task=bank['task'],
        bank=str(bank_path),bank_sha256=sha(bank_path),view=n['view'],view_spec=view,confidence=n['confidence'],
        source_review=str(review_path),source_review_sha256=sha(review_path),fit_result=str(fit_path),fit_result_sha256=sha(fit_path),
        cohort_sha256=binding['cohort_sha256'],trials_sha256=binding['trials_sha256'],source_ids=sources,
        selected_id=selected,nomination_counts=dict(counts),training_nominations=nominations,
        nomination_rule='Modal complete configuration+confidence across10 verified outer-TRAIN nominations; ties lower gain/window/dwell/threshold/stableid',
        nomination_uses_outer_scores=False,family_selected_by_prior_internal_validation=True,
        adaptive_internal=True,independent_final_test=False,human_fit_accepted=False,
        evidence_origin_manifest=str(origin),evidence_origin_manifest_sha256=sha(origin),
        snn_case=job['snn_case'],snn_case_identity=job['snn_case_identity'],source_job_manifest=str(jobs_path),
        source_job_manifest_sha256=sha(jobs_path),source_job_ref=job['kernel_slug'],
        code_sha256=sha(__file__),new_fits=0,new_neural_trials=0,
        deployment_use='Prospective fixed control baseline; no new predictive-validation or final-model claim')
    write(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('review-path','fit-path','output'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();r=lock(a.review_path,a.fit_path,a.output)
    print(json.dumps(dict(task=r['task'],selected_id=r['selected_id'],nomination_count=r['nomination_counts'][r['selected_id']],new_fits=0)))
