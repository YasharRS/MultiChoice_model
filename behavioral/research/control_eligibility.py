"""A minimal preferred-input response check, separate from human-fit criteria."""
import numpy as np


def preferred_response(items,choice,k,*,stimulus_label="40 Hz"):
    ids=[i for i,item in enumerate(items) if item is not None and item.get('control')=='preferred']
    if not ids:raise ValueError('Preferred controls missing')
    predictions=np.asarray(choice)[ids];labels=np.array([items[i]['preferred'] for i in ids]);correct=predictions==labels
    recall=[float(np.mean(correct[labels==c])) if np.any(labels==c) else 0. for c in range(k)]
    unique=float(np.mean(predictions>=0));accuracy=float(np.mean(correct))
    return dict(n=len(ids),unique_fraction=unique,preferred_accuracy=accuracy,recall=recall,
        eligible=bool(unique>=.5 and accuracy>1/k and all(v>0 for v in recall)),
        interpretation=f'Minimal nominal {stimulus_label} control responsiveness, not a statistical capacity proof or human-fit acceptance criterion.')
