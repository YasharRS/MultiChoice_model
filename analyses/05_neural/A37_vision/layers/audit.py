from pathlib import Path
import csv,re
base=Path("repos/MultiChoice_model/analyses")
dirs={d.name[:3]:d for d in base.glob('*/*') if d.is_dir() and d.name.startswith(('A','P'))}
import hashlib,json,subprocess,sys
import numpy as np
import pandas as pd
out=Path(__file__).resolve().parent
d=dirs['A41']
proof=subprocess.check_output([sys.executable,'-B',str(d/'verify.py'),'--artwork'],text=True)
key=['task','category','replacement_pct']
def get(j,n,query=None):
    z=pd.read_csv(dirs['A'+str(j)]/'files'/(n+'.csv'))
    if query:z=z.query(query)
    z=z[z.category!='all'].copy()
    z['replacement_pct']=z.replacement_pct.astype(int)
    z=z.set_index(key).sort_index()
    assert z.index.is_unique
    return z
g=get(41,'integrated_cells')
assert g.shape==(35,64) and np.isfinite(g.values).all()
seen=set()
def check(z,rename=None):
    z=z.rename(columns=rename or {})
    assert g.index.equals(z.index)
    for c in g.columns.intersection(z.columns):
        if c in seen: continue
        np.testing.assert_allclose(g[c],z[c],atol=1e-7,rtol=0)
        seen.add(c)
for j,n in [(40,'fit_cells'),(37,'vision_cells'),(38,'transfer_cells'),(39,'reader_cells'),(41,'origins_cells'),(41,'target_shares'),(41,'timeparts_cells')]:
    check(get(j,n))
check(get(41,'human_balance')[['weighting','correct_against_error','rival_loss','timeout_loss']])
check(get(41,'confidence_cells','screen=="C1"').add_prefix('confidence_'))
for stage in ['counts','allocation','input','pools','choice']:
    check(get(41,'scores_stages',f'cutoff=="crossing" and stage=="{stage}"')[['brier']],{'brier':'brier_'+stage})
check(get(41,'scores_readout','earlier=="native"')[['before']],{'before':'brier_native'})
assert not set(g)-seen,set(g)-seen
h=get(36,'human_cells')
for field in ('accuracy_pct','departure_ms','confidence'):
    np.testing.assert_allclose(g[field+'_human'],h[field],atol=1e-6,rtol=0)
assert (g.human_trials==h.n_trials).all()
for k in [3,4]:
    task=f'{k}class'
    z=np.load(f'outputs/origins_R10_stage6/cache/{task}.npz')
    manifest=json.loads((base.parent/f'publication/r10/{task}/extraction.json').read_bytes())['rows']
    assert len(manifest)==180*k
    idx=z['image']
    np.testing.assert_array_equal(np.bincount(idx*10+z['repeat']),np.ones(k*1800))
    for f in ['label','noise']:
        assert (z[f]==np.array([r[f] for r in manifest])[idx]).all()
    for (c,n),row in g.loc[task].iterrows():
        m=(z['classes'][z['label']]==c)&(z['noise']==n)
        assert m.sum()==360 and len(np.unique(idx[m]))==36
        assert (z['choice'][m]==-1).sum()==row.timeouts
        assert ((z['choice'][m]!=z['label'][m])&(z['choice'][m]>=0)).sum()==row.errors
files=sorted((d/'files').glob('*.csv'))
digests={}
for f in files:
    assert f.read_bytes()==(Path('outputs/origins_R10_stage6/rebuild')/f.name).read_bytes(),f
    digests[f.name]=hashlib.sha256(f.read_bytes()).hexdigest()
result=dict(conditions=len(g),data_columns=len(seen),paths=int(g.paths.sum()),human_trials=int(g.human_trials.sum()),verified_csv=digests,check=proof.splitlines())
for f in d.glob('*.md'):
    for ref in re.findall(r'\]\(([^)]+)\)',f.read_text(encoding='utf8')):
        ref=ref.strip('<>').split('#')[0]
        if ref and not ref.startswith('http'): assert (d/ref).exists(),ref
art=list((d/'files').glob('*.pdf'))+list((d/'files').glob('*.svg'))
assert len(art)==17
for f in art:
    assert f.read_bytes()==(Path('outputs/origins_R10_stage6/rebuild')/f.name).read_bytes(),f
result['verified_figures_and_report']={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in art}
(out/'A41_verification.json').write_text(json.dumps(result,indent=2))
g.to_csv(out/'A41_verified_cells.csv')
print(proof,len(seen),len(files))
print(g.groupby(level=0)[['errors','all_match','timeouts','from_input','from_pool','native_only']].sum())
