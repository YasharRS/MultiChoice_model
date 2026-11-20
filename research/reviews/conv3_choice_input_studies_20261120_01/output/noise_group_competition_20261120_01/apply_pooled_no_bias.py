"""Read all shared Conv3 option pools, without a noise input or learned bias."""
import numpy as np


def apply_pooled_no_bias(first_bin,weights_path,*,checkpoint_sha256,activation_sha256):
    first=np.asarray(first_bin)
    if first.dtype!=np.uint8 or first.ndim!=2 or first.shape[1]!=90000 or np.any(first>30):
        raise ValueError("Expected uint8 first-event bins of shape (N,90000), 0=silence and 1..30=first event.")
    with np.load(weights_path,allow_pickle=False) as source:
        if source["checkpoint_sha256"].item()!=checkpoint_sha256 or source["activation_sha256"].item()!=activation_sha256:
            raise ValueError("The visual checkpoint or physical activation differs from the fitted pools.")
        if not source["bias_is_zero"].item() or source["nominal_noise_required"].item():
            raise ValueError("Expected a noise-independent, zero-bias pool model.")
        if not np.array_equal(source["geometry"],[30,400,15,15]):raise ValueError("Conv3 geometry differs.")
        classes=source["classes"]
        members={str(name):(source[f"{name}_neuron_ids_0"],source[f"{name}_weights"]) for name in classes}
    events=np.zeros((len(first),30,len(classes)))
    for c,name in enumerate(classes):
        neurons,weights=members[str(name)]
        if np.any((neurons<0)|(neurons>=90000)) or np.any(weights<0):raise ValueError("Invalid neuron IDs or weights.")
        values=first[:,neurons]
        for b in range(1,31):events[:,b-1,c]=(values==b)@weights
    score=events.sum(1)
    exponential=np.exp(score-score.max(1,keepdims=True))
    return dict(classes=classes,weighted_first_event_by_bin=events,nonnegative_final_input=score,
        human_choice_probability=exponential/exponential.sum(1,keepdims=True),
        bias=np.zeros(len(classes)),nominal_noise_required=np.array(False))
