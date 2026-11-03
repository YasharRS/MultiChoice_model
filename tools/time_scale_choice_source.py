"""Specialize retained vector/scalar choice reviews to fixed-link time constants."""
import ast
from pathlib import Path

HELPERS='''

def point_jobs(manifest):
    return [(job,c) for job in manifest['jobs'] for c in job['native_plan']['candidates']]


def require_time_point(value,reference):
    from behavioral.research.bounded_time_scale_plan import candidate
    point=value['id'].split('-')[-1]
    if value!=candidate(reference,point):
        raise ValueError('Only the preregistered native time constant may change')
'''


def replace_once(raw,old,new):
    if raw.count(old)!=1:raise ValueError('Unexpected choice-review shape: '+old)
    return raw.replace(old,new)


def producer(root):
    raw=(Path(root)/'tools/screen_native_aware_choices_repair01.py').read_text(encoding='utf-8-sig')
    edits=(
        ("for job in jobs['jobs']:\n        candidate = job['native_plan']['candidates'][0]","for job,candidate in point_jobs(jobs):"),
        ("coverage['native_data_paths'] != 405", "coverage['native_data_paths'] != 405*len(job['native_plan']['candidates'])"),
        ("for name in ('gain', 'contrast', 'window_ms', 'circuit')", "for name in ('gain', 'contrast', 'window_ms', 'evidence_case', 'mapping_sha256')"),
        ("        candidate_ids.append(candidate['id'])", "        require_time_point(candidate,reference['candidate'])\n        candidate_ids.append(candidate['id'])"),
        ("len(candidate_ids) != 2", "len(candidate_ids) != 4"),
        ("native['native_data_paths'] != 810 or len(native['jobs']) != 2", "native['native_data_paths'] != 1620 or len(native['jobs']) != 3"),
        ("len(native['candidates']) != 2", "len(native['candidates']) != 4"),
        ("for job in jobs['jobs']:\n        spec = job['native_plan']['candidates'][0]", "for job,spec in point_jobs(jobs):"),
        ("candidate_inputs=len(jobs['jobs'])", "candidate_inputs=len(reg['candidate_ids'])"),
        ("bounded_coupling_external_H_R3_choice_screen_v29", "fixed_link_time_scale_external_R3_choice_screen_v29"),
    )
    out=raw
    for a,b in edits:out=replace_once(out,a,b)
    out=out.replace("if __name__ == '__main__':",HELPERS+"\n\nif __name__ == '__main__':")
    return out.encode('utf-8')


def reviewer(root):
    raw=(Path(root)/'tools/review_native_aware_choices_repair01.py').read_text(encoding='utf-8-sig')
    edits=(
        ("bank['native_data_paths'] != 810", "bank['native_data_paths'] != 1620"),
        ("len(bank['jobs']) != 2", "len(bank['jobs']) != 3"),
        ("len(producer['cases']) != 2", "len(producer['cases']) != 4"),
        ("next(j for j in jobs['jobs'] if j['native_plan']['candidates'][0]['id'] == case['candidate']['id'])", "next(j for j in jobs['jobs'] if any(c['id']==case['candidate']['id'] for c in j['native_plan']['candidates']))"),
        ("case['candidate'] != job['native_plan']['candidates'][0]", "case['candidate'] not in job['native_plan']['candidates']"),
        ("for name in ('gain', 'contrast', 'window_ms', 'circuit')", "for name in ('gain', 'contrast', 'window_ms', 'evidence_case', 'mapping_sha256')"),
        ("        ids = reference['image_indices']", "        require_time_point(case['candidate'],reference['candidate'])\n        ids = reference['image_indices']"),
        ("independent_external_H_R3_coupling_choice_TRAIN_verification_v29", "independent_fixed_link_time_scale_choice_TRAIN_verification_v29"),
    )
    out=raw
    for a,b in edits:out=replace_once(out,a,b)
    out=out.replace("if __name__ == '__main__':",HELPERS+"\n\nif __name__ == '__main__':")
    return out.encode('utf-8')


def check_math(root):
    for before,after,names in (
        ('tools/screen_native_aware_choices_repair01.py',producer(root),('own_rows','stream_map','load_rows')),
        ('tools/review_native_aware_choices_repair01.py',reviewer(root),('response_counts','scalar_metrics','independent_train'))):
        old={n.name:ast.dump(n,include_attributes=False) for n in ast.parse((Path(root)/before).read_text(encoding='utf-8-sig')).body if isinstance(n,ast.FunctionDef)}
        new={n.name:ast.dump(n,include_attributes=False) for n in ast.parse(after).body if isinstance(n,ast.FunctionDef)}
        if any(old[n]!=new[n] for n in names):raise ValueError('Human grouping or independent response mathematics changed')


if __name__=='__main__':
    root=Path(__file__).resolve().parents[1];check_math(root)
    for name,fn in (('screen_time_scale_choices.py',producer),('review_time_scale_choices.py',reviewer)):
        with (root/'tools'/name).open('xb') as stream:stream.write(fn(root))
