"""Propose full-corpus Wang trials from measured, compatible objective values."""

from argparse import ArgumentParser
from dataclasses import fields, replace
import hashlib
import json
import os
from pathlib import Path

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np

from decision.synaptic_precision import SynapticCircuit


INITIAL = {
    'w_plus': (1.4, 1.9), 'inhibition_scale': (.75, 1.25),
    'nmda_conductance_scale': (.85, 1.15), 'tau_nmda_ms': (80., 120.),
}
EXPANDED = {
    **INITIAL, 'excitatory_tau_ms': (16., 24.), 'inhibitory_tau_ms': (8., 12.),
    'gaba_decay_ms': (4., 6.), 'background_scale': (.975, 1.025),
}
CHOICE_GUARDS = ('choice_jsd', 'accuracy_mae', 'max_response_bias', 'tie_fraction', 'timeout_fraction')
GUARD_TOLERANCE = 1e-12
TASKS = ('3class', '4class')
ACCOUNTS = {'yasharrs': 'yasharrs', 'yshahir': 'yshahir', 'aahm18766': 'aahm18766',
            'yasharrshahir': 'personal', 'ibrainbytes': 'ibrainbytes', 'barekati77': 'barekati77',
            'hmohammadi03': 'hmohammadi03', 'thisisyrs': 'thisisyrs'}
SCHEMA = 'final_wang_search_inputs_v1'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def bind(path):
    path = Path(path).resolve(strict=True)
    with path.open('rb') as stream:
        return {'path': str(path), 'sha256': hashlib.file_digest(stream, 'sha256').hexdigest()}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def checked(reference):
    require(bind(reference['path']) == reference, 'An immutable optimization input changed')
    return read(reference['path'])


def save(path, payload):
    with Path(path).open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return bind(path)


def circuit(values):
    instance = SynapticCircuit(**{f.name: values[f.name] for f in fields(SynapticCircuit)})
    require(instance.to_dict() == values, 'Expanded circuit and derived coefficients differ')
    return instance


def measurement_circuit(result):
    """Bind a measured cost to the circuit actually attested by its evaluation."""
    setting = result.get('candidate_setting')
    if setting is None:
        reference = result['reference']
        require(bind(reference['path']) == reference, 'Archived reference endpoints changed')
        with Path(reference['path']).open(encoding='utf-8-sig') as stream:
            setting = json.loads(next(line for line in stream if line.strip()))['setting']
    archived = setting['circuit']
    physical = SynapticCircuit.from_dict(archived).to_dict()
    require(all(key in physical and physical[key] == value for key,value in archived.items()),
            'The score attests an incompatible physical circuit')
    return physical


def coordinates(parameters, center, bounds):
    if set(parameters) != set(center) or any(parameters[key] != center[key] for key in parameters
            if key not in {*bounds, 'w_minus', 'effective_w_plus', 'effective_w_minus'}):
        return None
    unit = np.array([(parameters[key] - low)/(high-low) for key, (low,high) in bounds.items()])
    return unit if np.isfinite(unit).all() and ((unit >= 0) & (unit <= 1)).all() else None


def proposal_pool(dim, seed, center, nearest, local, trust_half_width=None):
    from scipy.stats import qmc
    unit = qmc.Sobol(d=dim, scramble=True, seed=seed).random_base2(m=11)
    if trust_half_width is not None:
        low = np.maximum(center-trust_half_width, 0.)
        high = np.minimum(center+trust_half_width, 1.)
        unit = low + unit*(high-low)
    elif local:
        unit = np.clip(center + (unit-.5)*.60, 0., 1.)
    return unit[np.min(np.linalg.norm(unit[:,None,:] - nearest[None,:,:], axis=-1), axis=1) >= .07]


def gaussian_process(X, Y):
    import torch
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import SingleTaskGP
    from botorch.models.transforms.outcome import Standardize
    from gpytorch.mlls import ExactMarginalLogLikelihood

    train = torch.tensor(X, dtype=torch.double)
    outputs = torch.tensor(Y, dtype=torch.double)
    model = SingleTaskGP(train, outputs, outcome_transform=Standardize(m=Y.shape[-1]))
    fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model),
                     optimizer_kwargs={'options': {'maxiter': 200}}, max_attempts=2)
    return train, model


def candidates(X, Y, banned, center, model_center, count, seed, expanded, pending_inputs=(), trust_half_width=None):
    def embed(points):
        inputs = np.broadcast_to(model_center, (len(points), len(model_center))).copy()
        inputs[:, :len(center)] = points
        return inputs

    eligible_gp = len(X) >= 4 and np.linalg.matrix_rank(X-X.mean(axis=0)) >= 3
    pool = proposal_pool(len(center), seed, center, banned, expanded or not eligible_gp, trust_half_width)
    require(len(pool) >= count, 'Insufficient distinct points in the registered parameter range')
    selected, warnings = [], []
    if eligible_gp:
        import torch
        from botorch.acquisition.logei import qLogNoisyExpectedImprovement
        from botorch.acquisition.objective import GenericMCObjective
        from botorch.sampling.normal import SobolQMCNormalSampler

        torch.set_num_threads(1)
        torch.manual_seed(seed)
        try:
            constant_nonbinding = ((np.ptp(Y[:,1:],axis=0) <= GUARD_TOLERANCE)
                                   & (Y[:,1:].max(axis=0) <= GUARD_TOLERANCE))
            # An unchanged guard supplies no GP information. Actual promotion still checks all five.
            data = Y[:,np.r_[True,~constant_nonbinding]]
            train, model = gaussian_process(X,data)
            for _ in range(count):
                pending_rows = [*pending_inputs, *(embed(selected) if selected else [])]
                pending = torch.tensor(np.array(pending_rows), dtype=torch.double) if pending_rows else None
                acq = qLogNoisyExpectedImprovement(model, X_baseline=train, X_pending=pending,
                        objective=GenericMCObjective(lambda z, X=None: z[...,0]),
                        constraints=[lambda z, k=k: z[...,k] - GUARD_TOLERANCE
                                     for k in range(1,data.shape[1])] or None,
                        sampler=SobolQMCNormalSampler(torch.Size([64]), seed=seed), prune_baseline=False)
                with torch.no_grad():
                    values = torch.cat([acq(part[:,None,:]) for part in
                                           torch.tensor(embed(pool), dtype=torch.double).split(128)]).cpu().numpy()
                require(np.isfinite(values).all(), 'Nonfinite acquisition values')
                point = pool[int(values.argmax())]
                selected.append(point)
                pool = pool[np.linalg.norm(pool-point, axis=1) >= .07]
            return selected, 'BoTorch_constrained_qLogNEI', warnings
        except (ArithmeticError, RuntimeError, ValueError) as exc:
            warnings.append(f'{type(exc).__name__}: GP acquisition failed; preserved Sobol exploration')
            selected = []
            pool = proposal_pool(len(center), seed, center, banned, True, trust_half_width)
    for _ in range(count):
        support = np.vstack([banned,*selected]) if selected else banned
        distance = np.min(np.linalg.norm(pool[:,None,:]-support[None,:,:],axis=-1),axis=1)
        point = pool[int(distance.argmax())]
        selected.append(point)
        pool = pool[np.linalg.norm(pool-point,axis=1) >= .07]
    return selected, 'Sobol_maximin_initialization', warnings


def find_requests(spec_path, task, wave, accounts, output, *, trust_half_width=None):
    spec_ref = bind(spec_path)
    spec = checked(spec_ref)
    require(spec['schema'] == SCHEMA and task in TASKS and wave in (1,2,3)
            and 1 <= len(accounts) <= 3 and len(accounts) == len(set(accounts))
            and set(accounts) <= set(ACCOUNTS), 'Unexpected search stage or account assignment')
    require(trust_half_width is None or (wave < 3 and .10 <= trust_half_width <= .50),
            'A bounded initial parameter neighborhood is required')
    checked(spec['objective_registration'])
    task_data = spec['tasks'][task]
    center = task_data['incumbent_parameters'] if wave < 3 else task_data['expanded_parameters']
    instance = circuit(center)
    bounds = INITIAL if wave < 3 else EXPANDED
    current = coordinates(center, center, bounds)
    model_center = coordinates(center, center, EXPANDED)
    require(current is not None and model_center is not None, 'Incumbent is outside the prospective search bounds')
    train, scores, refs, reserved, pending = [], [], [], [current], []
    for point in task_data.get('reservations', []):
        physical = coordinates(point, center, bounds)
        if physical is not None:
            reserved.append(physical)
    for point in task_data.get('pending', []):
        circuit(point)
        model_point = coordinates(point, center, EXPANDED)
        require(model_point is not None and not any(np.array_equal(model_point, prior) for prior in pending),
                'Duplicate or incompatible pending circuit')
        pending.append(model_point)
        physical = coordinates(point, center, bounds)
        if physical is not None:
            reserved.append(physical)
    for row in task_data['measurements']:
        require(row['repeat_ids'] == [0], 'R3/R10 observations cannot be mixed with the R1 objective')
        result = checked(row['score'])
        require(result['task'] == task and result['repeats'] == 1 and result['registration'] == spec['objective_registration']
                and result['actual_native_objective'] is True and result['complete_coverage'] is True,
                'A score is not an actual eligible same-study measurement')
        require(circuit(row['parameters']).to_dict() == measurement_circuit(result),
                'Measured cost does not belong to the proposed circuit')
        model_units = coordinates(row['parameters'], center, EXPANDED)
        if model_units is None:
            continue
        active_units = coordinates(row['parameters'],center,bounds)
        if active_units is not None:
            reserved.append(active_units)
        require(set(result['guard_deltas']) == set(CHOICE_GUARDS), 'Missing measured choice guards')
        vector = [-result['J'], *(result['guard_deltas'][n] for n in CHOICE_GUARDS)]
        require(np.isfinite(vector).all() and not any(np.array_equal(model_units, old) for old in train),
                'Nonfinite or duplicate exact observation')
        train.append(model_units); scores.append(vector); refs.append(row['score'])
    require(bool(train) and any(np.array_equal(model_center, row) for row in train),
            'A verified same-objective R1 incumbent is required')
    require(not any(np.array_equal(a,b) for a in train for b in pending),
            'A cost already received cannot remain pending')
    seed = 20261116 + 10*int(task[0]) + wave
    points, method, warnings = candidates(np.array(train),np.array(scores),np.array(reserved), current, model_center,
                                          len(accounts),seed,wave==3,pending_inputs=pending,
                                          trust_half_width=trust_half_width)
    rows = []
    for slot, (point,account) in enumerate(zip(points,accounts,strict=True),1):
        update = {key: float(low + x*(high-low)) for x,(key,(low,high)) in zip(point,bounds.items(),strict=True)}
        values = replace(instance, **update).to_dict()
        digest = hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()[:12]
        rows.append(dict(request_id=f'final-wang-{task[0]}c-w{wave}-{slot}-{digest}', task=task, account=account,
                         profile=ACCOUNTS[account], parameters=values, repeat_ids=[0],
                         search_stage='expanded' if wave == 3 else 'initial'))
    return save(output, dict(schema='final_wang_native_requests_v1', requests=rows,
                             provenance=dict(source=bind(__file__), inputs=spec_ref, training_measurements=refs,
                                             task=task,wave=wave,method=method,diagnostics=warnings,
                                             bounds=bounds, fitted_surrogate_covariates=list(EXPANDED),
                                             outside_slice_observations_model_all_eight_coordinates=True,
                                             trust_half_width=trust_half_width,
                                             seed=seed,pending_count=len(pending),pending_not_measurements=True)))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--task',choices=TASKS,required=True)
    parser.add_argument('--wave',type=int,choices=(1,2,3),required=True)
    parser.add_argument('--account',action='append',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--trust-half-width',type=float)
    args = parser.parse_args()
    print(json.dumps(find_requests(args.inputs,args.task,args.wave,args.account,args.output,
                                   trust_half_width=args.trust_half_width)))
