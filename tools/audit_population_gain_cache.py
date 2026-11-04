"""Read bank metadata for pre-existing identical fixed-head gain components."""
from pathlib import Path
import json
import sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.population_gain_api import BASE,read,bind
from tools.kaggle_parallel_vision import write_json
from behavioral.research.population_gain_plan import HEADS


def audit(output):
    output=Path(output)
    if output.exists():raise FileExistsError('Preserve metadata audit')
    rows=[];files=[];errors=[]
    def visit(value,at,path):
        if isinstance(value,dict):
            mapping=value.get('mapping_sha256')
            matches=[task for task,cases in HEADS.items() if mapping==cases.get('coupling_positive' if task=='3class' else 'causal-kernel')]
            if matches and 'gain' in value and 'contrast' in value:
                task=matches[0];old=value.get('input_compression',{})
                gain=value['gain']*old.get('gain_fraction',1.)
                contrast=value['contrast']*old.get('contrast_fraction',1.)
                row=dict(bank=str(path),json_location=at,task=task,candidate=value.get('id'),mapping_sha256=mapping,
                         declared_gain=value['gain'],effective_gain=gain,effective_contrast=contrast,
                         window_ms=value.get('window_ms'),circuit=value.get('circuit'),input_compression=old)
                if contrast==(.25 if task=='3class' else 1.) and value.get('window_ms')==1000.:
                    rows.append(row)
            for key,item in value.items():visit(item,at+'/'+str(key),path)
        elif isinstance(value,list):
            for i,item in enumerate(value):visit(item,at+'/'+str(i),path)
    for path in sorted((ROOT.parent/'work/kaggle_parallel_vision').glob('*/verified*/comparison.json')):
        try:
            value=read(path)
            if value.get('status')!='verified':continue
            files.append(bind(path));visit(value,'',path)
        except (OSError,ValueError) as exc:errors.append(dict(path=str(path),error=type(exc).__name__))
    result=dict(schema='fixed_head_population_gain_prior_metadata_audit_v30',status='metadata_audit_complete',
                searched='Every verified*/comparison.json under work/kaggle_parallel_vision; bank metadata only, not a claim of every historical artifact format.',
                verified_bank_metadata=files,matches=rows,unreadable=errors,
                human_outcomes_scored=False,new_native_paths=0,goal_complete=False)
    write_json(output,result)
    print(json.dumps(dict(banks=len(files),matches=len(rows),errors=len(errors),points=[(r['task'],r['effective_gain'],r['candidate']) for r in rows])))


if __name__=='__main__':audit(BASE/'population_gain_cache_audit_01.json')
