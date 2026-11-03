"""Assemble retained/new CPU reference arrays; no new neural simulation."""
import argparse
from pathlib import Path
import json
import shutil
import sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.review_bounded_time_scale_fixtures import bind,bound,review
from behavioral.research.bounded_time_scale_validation import parameter_cases,checked_reference


def prepare(original,extra,verified,output):
    original,extra,verified,output=map(lambda p:Path(p).resolve(),(original,extra,verified,output))
    if output.exists():raise FileExistsError('Preserve every validation-reference assembly')
    old=json.loads(original.read_text());new=json.loads(extra.read_text());proof=json.loads(verified.read_text())
    if (proof['status']!='verified_saved_CPU_arrays_CUDA_pending' or proof['report']!=bind(extra)
            or proof['original_CPU_reference']!=bind(original) or not old['passed'] or not new['passed']):
        raise ValueError('Both retained reference and independently reviewed CPU fixtures required')
    cases=parameter_cases();items={}
    for name,spec in old['cases']['3']['files'].items():
        path=original.parent/spec['path']
        if bind(path)['sha256']!=spec['sha256']:raise ValueError('Retained reference changed')
        items[name]=path
    for case in new['cases']:items[case['id']+'.npz']=bound(case['snapshot'])
    if set(items)!={'fixture.npz',*(name+'.npz' for name in cases)}:
        raise ValueError('Exact five retained plus eight new-value cases required')
    output.mkdir(parents=True)
    files={}
    for name,path in sorted(items.items()):
        target=output/name;shutil.copyfile(path,target)
        spec=bind(target)
        if spec['sha256']!=bind(path)['sha256']:raise ValueError('Copied CPU fixture differs')
        files[name]=dict(path=name,sha256=spec['sha256'])
    value=dict(schema='combined_original_and_registered_time_scale_CPU_v29',passed=True,
        source_hashes=old['source_hashes'],
        retained_original_CPU_report_sha256=bind(original)['sha256'],
        additional_CPU_report_sha256=bind(extra)['sha256'],additional_CPU_review_sha256=bind(verified)['sha256'],
        parameter_cases={name:[p.to_dict() for p in ps] for name,ps in cases.items()},
        cases={'3':dict(config=new['config'],files=files)},new_simulations=0,human_outcomes_included=False)
    (output/'report.json').write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')
    checked_reference(output,3)
    return dict(status='combined_CPU_reference_verified_CUDA_pending',files=len(files),new_simulations=0)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('original','extra','verified','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();print(json.dumps(prepare(a.original,a.extra,a.verified,a.output)))
