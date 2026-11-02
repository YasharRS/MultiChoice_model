"""Small analytic probability decoder for failure localization, never Wang.

Two nonnegative weights combine early and full-window class evidence. The
weights are common to every class/noise within a task. Full-window features
are retrospective diagnostics, not causal input available before the window
ends. Probabilities do not replace neural choices, ties or timeouts.
"""
from __future__ import annotations
import time
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, rel_entr
from behavioral.pilot.observation import balanced_weights
from behavioral.research.pooled_observation import normalized_rows, endpoint_valid, make_target


def validate_features(early, full):
    early, full = np.asarray(early, float), np.asarray(full, float)
    if (early.ndim != 2 or early.shape != full.shape or early.shape[1] not in (3, 4)
            or not np.isfinite(early).all() or not np.isfinite(full).all()
            or np.any(early < 0) or np.any(full < 0)):
        raise ValueError('Finite nonnegative aligned early/full class evidence required')
    return early, full


def probabilities(theta, early, full):
    early, full = validate_features(early, full); theta = np.asarray(theta, float)
    if theta.shape != (2,) or not np.isfinite(theta).all() or np.any(theta < 0) or np.any(theta > 100):
        raise ValueError('Two shared nonnegative diagnostic weights in[0,100] required')
    logits = theta[0]*early+theta[1]*full
    return np.exp(logits-logsumexp(logits, axis=1, keepdims=True))


def targets(rows, samples, k):
    """Endpoint masks and balanced person/source/condition weights stay intact."""
    valid = [r for r in normalized_rows(rows, k) if endpoint_valid(r, 'choice')]
    weights = balanced_weights(valid, True); index = {(r['source_id'], r['noise_level']): i for i, r in enumerate(samples)}
    if len(index) != len(samples):
        raise ValueError('Unique feature source/noise identities required')
    counts = np.zeros((len(samples), k), float); image_ids = []
    for row, weight in zip(valid, weights):
        at = index[row['source_id'], row['noise_level']]
        if samples[at]['label'] != row['true_label_vision']:
            raise ValueError('Audited image/class alignment differs')
        counts[at, row['choice_vision']] += weight; image_ids.append(at)
    selected = np.unique(image_ids)
    if not len(selected) or not np.isclose(counts.sum(), 1.):
        raise ValueError('Positive balanced TRAIN choice observations required')
    return selected, counts[selected]


def objective(theta, early, full, counts):
    """Exact analytic diagnostic cross-entropy, not a Wang likelihood."""
    logits = theta[0]*early+theta[1]*full; logp = logits-logsumexp(logits, axis=1, keepdims=True)
    p = np.exp(logp); mass = counts.sum(1); residual = mass[:, None]*p-counts
    value = -float(np.sum(counts*logp)/mass.sum())
    gradient = np.array([np.sum(residual*early), np.sum(residual*full)])/mass.sum()
    return value, gradient


def fit(rows, samples, early, full, k, *, deadline):
    early, full = validate_features(early, full); selected, counts = targets(rows, samples, k)
    e, f = early[selected], full[selected]; initial = np.array([1., 1.]); start, _ = objective(initial, e, f, counts)
    calls = 0
    def fun(theta):
        nonlocal calls
        if time.monotonic() >= deadline:
            raise TimeoutError('Retained diagnostic fitting deadline; no retry')
        calls += 1; return objective(theta, e, f, counts)
    try:
        result = minimize(fun, initial, jac=True, method='L-BFGS-B', bounds=[(0., 100.), (0., 100.)],
            options=dict(maxiter=200, ftol=1e-12, gtol=1e-8, maxls=30))
        value, gradient = objective(result.x, e, f, counts)
        valid = result.success and np.isfinite(value) and value <= start+1e-12
        answer = dict(status='converged' if valid else 'nonconverged_or_worse', initial_weights=initial.tolist(),
            initial_loss=start, loss=value, weights=result.x.tolist(), gradient=gradient.tolist(),
            solver_success=bool(result.success), message=str(result.message), iterations=int(result.nit), evaluations=calls,
            fit_images=len(selected), human_rows=len(rows), held_outcomes_used=False, actual_Wang_fitted=False)
        if valid:
            p = probabilities(result.x, e, f); x = np.stack([e, f], axis=-1)
            center = np.einsum('nk,nkd->nd', p, x); mass = counts.sum(1)
            hessian = (np.einsum('n,nk,nki,nkj->ij', mass, p, x, x)
                       -np.einsum('n,ni,nj->ij', mass, center, center))/mass.sum()
            eig = np.linalg.eigvalsh(hessian)
            answer.update(hessian_eigenvalues=eig.tolist(), weights_are_biological_parameters=False,
                identifiable_diagnostic_weights=bool(eig[0] > 1e-12 and eig[-1]/eig[0] < 1e8))
        return answer
    except TimeoutError as exc:
        return dict(status='deadline', error=str(exc), evaluations=calls, held_outcomes_used=False, actual_Wang_fitted=False)


def noimage_probabilities(train, samples, norms, k):
    target = make_target(train, k, norms=norms); by_noise = {}
    for noise in {g[0] for g in target.groups}:
        rows = [target.matrix[i] for i, group in enumerate(target.groups) if group[0] == noise and np.isfinite(target.matrix[i]).all()]
        by_noise[noise] = np.mean(rows, axis=0)
    return np.stack([by_noise[s['noise_level']] for s in samples])


def score(rows, samples, prediction, norms, k):
    """Choice-only arithmetic summaries, including native ties/no-decisions."""
    prediction = np.asarray(prediction, float)
    if (prediction.shape not in ((len(samples), k), (len(samples), k+2)) or not np.isfinite(prediction).all()
            or np.any(prediction < 0) or not np.allclose(prediction.sum(1), 1., atol=1e-12, rtol=0)):
        raise ValueError('Every image requires a valid declared probability distribution')
    if prediction.shape[1] == k:
        prediction = np.pad(prediction, ((0, 0), (0, 2)))
    target = make_target(rows, k, norms=norms); valid = [r for r in target.rows if endpoint_valid(r, 'choice')]
    weights = balanced_weights(valid, True); index = {(s['source_id'], s['noise_level']): i for i, s in enumerate(samples)}
    group_index = {g: i for i, g in enumerate(target.groups)}; matrix = np.zeros_like(target.matrix); totals = np.zeros(len(matrix))
    image_counts = np.zeros_like(prediction)
    for row, weight in zip(valid, weights):
        at = index[row['source_id'], row['noise_level']]; g = group_index[row['noise_level'], row['true_label_vision']]
        matrix[g] += weight*prediction[at]; totals[g] += weight
        image_counts[at, row['choice_vision']] += weight
    observed = totals > 0; matrix[observed] /= totals[observed, None]
    if not observed.all():
        raise ValueError('Missing observed choice groups cannot become valid scores')
    def js(h, m):
        mid = .5*(h+m)
        return np.sum(.5*rel_entr(h, mid)+.5*rel_entr(m, mid), axis=1)/np.log(2)
    labels = np.array([g[1] for g in target.groups]); human_acc = target.matrix[np.arange(len(matrix)), labels]
    model_acc = matrix[np.arange(len(matrix)), labels]
    mass = image_counts.sum(1); keep = mass > 0; h_image = image_counts[keep]/mass[keep, None]
    per_image = float(np.average(js(h_image, prediction[keep]), weights=mass[keep]))
    brier = float((np.sum(mass[:, None]*prediction**2)-2*np.sum(image_counts*prediction)+mass.sum())/mass.sum())
    curves = [dict(noise_level=g[0], label=g[1], human_accuracy=float(human_acc[i]), model_accuracy=float(model_acc[i]),
        human_response=target.matrix[i].tolist(), model_response=matrix[i].tolist(), human_rows=target.counts['choice'][i]) for i, g in enumerate(target.groups)]
    return dict(choice_jsd=float(np.mean(js(target.matrix, matrix))), accuracy_mae=float(np.mean(abs(human_acc-model_acc))),
        per_image_jsd=per_image, one_hot_brier=brier, curves=curves, human_rows=len(rows),
        valid_choice_rows=len(valid), condition_groups=[list(g) for g in target.groups],
        human_response_matrix=target.matrix.tolist(), model_response_matrix=matrix.tolist(),
        human_valid_counts=target.counts['choice'], actual_Wang_fitted=False)
