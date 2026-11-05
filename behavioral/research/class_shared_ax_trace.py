"""Read-only local Ax GP checkpoints; never fit, ask or upload observations."""
from pathlib import Path
import json,math,random
import numpy as np
from behavioral.research.goal33_ax_search import bind
from tools.kaggle_parallel_vision import write_json


def marginal_values(model):
    import torch
    from gpytorch.mlls import ExactMarginalLogLikelihood
    models=list(model.models) if hasattr(model,'models') else [model]
    values=[]
    for gp in models:
        gp.train();gp.likelihood.train()
        with torch.no_grad():
            value=float(ExactMarginalLogLikelihood(gp.likelihood,gp)(gp(*gp.train_inputs),gp.train_targets).sum())
        if not math.isfinite(value):raise ValueError('Nonfinite saved GP likelihood')
        values.append(value)
    return values


def load_owned_model(binding):
    """Only our own already SHA-bound local model; never an external pickle."""
    import torch
    if bind(binding['path'])!=binding:raise ValueError('Saved GP bytes changed')
    return torch.load(binding['path'],map_location='cpu',weights_only=False)


def capture(client,row,folder):
    import torch
    destination=Path(folder)/('trial_'+str(row['trial_index']))
    py_rng=random.getstate();np_rng=np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[]):
            destination.mkdir(parents=True,exist_ok=False)
            adapter=client.generation_strategy.adapter;model=adapter.botorch_model
            if not all(torch.isfinite(p).all() for p in model.parameters()):raise ValueError('Nonfinite GP parameters')
            df=client.experiment.lookup_data().df
            rows=[dict(trial_index=int(r['trial_index']),metric_name=str(r['metric_name']),mean=float(r['mean']),
                       sem=None if np.isnan(r['sem']) else float(r['sem'])) for _,r in df.iterrows()]
            if any(r['sem'] is not None for r in rows):raise ValueError('R1 SEM must stay unknown')
            model_path=destination/'owned_GP_model.pt';torch.save(model,model_path)
            portable=destination/'GP_tensors.pt'
            datasets=[dict(X=d.X.detach().cpu(),Y=d.Y.detach().cpu(),
                Yvar=None if d.Yvar is None else d.Yvar.detach().cpu(),
                feature_names=d.feature_names,outcome_names=d.outcome_names) for d in adapter.generator.surrogate.training_data]
            torch.save(dict(state_dict=model.state_dict(),datasets=datasets),portable)
            standard=adapter.transforms.get('StandardizeY')
            winsor=adapter.transforms.get('Winsorize');bilog=adapter.transforms.get('BilogY')
            scale=None if standard is None else dict(mean={n:float(v) for n,v in standard.Ymean.items()},
                std={n:float(v) for n,v in standard.Ystd.items()})
            clone=load_owned_model(bind(model_path));likelihood=marginal_values(clone)
            trace=dict(schema='owned_class_shared_Ax_GP_trace_v33',status='captured_no_refit',
                trial_index=row['trial_index'],parameters=row['parameters'],model=bind(model_path),tensors=bind(portable),
                model_class=type(model).__name__,parameter_order=list(adapter.parameters),
                acquisition=adapter.generator.botorch_acqf_class.__name__,actual_metric_rows=rows,
                adapter_transform_order=list(adapter.transforms),
                winsor_cutoffs={} if winsor is None else {n:[float(v) if math.isfinite(v) else None for v in values]
                    for n,values in winsor.cutoffs.items()},
                bilog_bounds={} if bilog is None else {n:float(v) for n,v in bilog.metric_to_bound.items()},
                Y_standardization=scale,MLL_parts=likelihood,source=bind(__file__),
                new_fits=0,held_human_outcomes_read=False,checkpoint_contains_no_raw_human_rows=True,
                trusted_model_scope='Only locally produced, SHA-bound own model; not arbitrary uploaded pickles')
            write_json(destination/'trace.json',trace)
            return dict(status='captured_no_refit',trace=bind(destination/'trace.json'))
    except Exception as exc:
        # Keep the proposal even if diagnostics fail: never silently re-ask.
        destination.mkdir(parents=True,exist_ok=True)
        write_json(destination/'trace_failure.json',dict(status='needs_diagnostic_repair_no_reask',
            trial_index=row['trial_index'],parameters=row['parameters'],error=type(exc).__name__+': '+str(exc)))
        return dict(status='needs_diagnostic_repair_no_reask',failure=bind(destination/'trace_failure.json'))
    finally:
        random.setstate(py_rng);np.random.set_state(np_rng)


def review(binding,state):
    import torch
    if binding.get('status')!='captured_no_refit':raise ValueError('Incomplete GP trace: preserve existing proposal')
    spec=binding['trace']
    if bind(spec['path'])!=spec:raise ValueError('GP trace changed')
    r=json.loads(Path(spec['path']).read_text(encoding='utf-8-sig'))
    actual=[v for v in state['records'] if v['status'] in ('valid','measured_infeasible')]
    expected={(v['trial_index'],n):x for v in actual for n,x in dict(J=v['objective'],**v['constraints']).items()}
    rows=r['actual_metric_rows']
    if (len(rows)!=len(expected) or {(v['trial_index'],v['metric_name']):v['mean'] for v in rows}!=expected
            or any(v['sem'] is not None for v in rows) or r['acquisition']!='qLogNoisyExpectedImprovement'
            or bind(r['source']['path'])!=r['source']):raise ValueError('GP trained on foreign or fantasy observations')
    model=load_owned_model(r['model'])
    if bind(r['tensors']['path'])!=r['tensors']:raise ValueError('Portable GP state changed')
    tensors=torch.load(r['tensors']['path'],map_location='cpu',weights_only=True)
    if (set(tensors['state_dict'])!=set(model.state_dict()) or
            any(not torch.equal(value,tensors['state_dict'][name]) for name,value in model.state_dict().items())):
        raise ValueError('Full and portable GP weights differ')
    if not all(torch.isfinite(p).all() for p in model.parameters()):raise ValueError('Nonfinite GP weights')
    np.testing.assert_allclose(marginal_values(model),r['MLL_parts'],rtol=0,atol=1e-9)
    # Independently reconstruct every adapter-normalized input and outcome.
    from behavioral.research.class_shared_coupling_ax import ORDER,BOUNDS
    params={v['trial_index']:v['parameters'] for v in actual}
    units={i:dict(zip(ORDER,(np.array([p[n] for n in ORDER])-BOUNDS[:,0])/(BOUNDS[:,1]-BOUNDS[:,0]))) for i,p in params.items()}
    transformed={}
    for metric in ('J',*actual[0]['constraints']):
        values=np.array([expected[i,metric] for i in params])
        # Replay the pinned Ax defaults rather than assuming raw-Y standardization.
        q1=np.percentile(values,25,method='lower');q3=np.percentile(values,75,method='higher')
        hi=q3+1.5*(q3-q1) if metric=='J' else max(q3,0.)+1.5*(max(q3,0.)-q1)
        cutoff=r['winsor_cutoffs'].get(metric)
        if cutoff is None or cutoff[0] is not None:raise ValueError('Unexpected default lower winsorization')
        np.testing.assert_allclose(cutoff[1],hi,rtol=0,atol=1e-12)
        values=np.clip(values,-np.inf,hi)
        if metric in r['bilog_bounds']:
            if metric=='J' or r['bilog_bounds'][metric]!=0.:raise ValueError('Constraint boundary changed')
            values=np.sign(values)*np.log1p(np.abs(values))
        elif metric!='J':raise ValueError('Expected the pinned signed constraint transform')
        mean=float(values.mean());std=float(values.std(ddof=1))
        if std<1e-8:std=1.
        if r['Y_standardization'] is None:raise ValueError('Expected explicit Ax standardization')
        np.testing.assert_allclose([r['Y_standardization']['mean'][metric],r['Y_standardization']['std'][metric]],
            [mean,std],rtol=0,atol=1e-12)
        transformed[metric]={i:float((value-mean)/std) for i,value in zip(params,values)}
    for data in tensors['datasets']:
        X=data['X'].numpy();Y=data['Y'].numpy();outcomes=data['outcome_names'];features=data['feature_names'];seen=set()
        for x,y in zip(X,Y):
            inputs=units if 'UnitX' in r['adapter_transform_order'] else params
            matches=[i for i,u in inputs.items() if np.allclose(x,[u[n] for n in features],rtol=0,atol=1e-12)]
            if len(matches)!=1 or matches[0] in seen:raise ValueError('Saved GP inputs differ from actual trial parameters')
            seen.add(matches[0]);np.testing.assert_allclose(y,[transformed[n][matches[0]] for n in outcomes],rtol=0,atol=1e-10)
        if seen!=set(params):raise ValueError('GP is missing actual observations')
        if data['Yvar'] is not None and not torch.isnan(data['Yvar']).all():raise ValueError('Unknown R1 variance was fabricated')
    return dict(status='verified_owned_GP_weights_MLL_and_actual_training_data',trace=spec,
        observed_points=len(actual),actual_metric_rows=len(rows),MLL_parts=r['MLL_parts'],new_fits=0)
