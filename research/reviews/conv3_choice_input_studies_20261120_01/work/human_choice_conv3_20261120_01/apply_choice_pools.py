"""Apply the released human-choice Conv3 pools without human or true-class inputs."""
from argparse import ArgumentParser
import csv
from pathlib import Path
import numpy as np


def softmax(values):
    centered=values-values.max(axis=-1,keepdims=True)
    probability=np.exp(centered)
    return probability/probability.sum(axis=-1,keepdims=True)


def apply_choice_pools(first_bin,weights_path,noise,*,checkpoint_sha256,activation_sha256):
    first=np.asarray(first_bin)
    if first.dtype!=np.uint8 or first.ndim!=2 or first.shape[1]!=90000 or np.any(first>30):
        raise ValueError("Expected uint8 first-event bins shaped (N,90000), with 0=silence and 1..30=first event.")
    with np.load(weights_path,allow_pickle=False) as source:
        if source["checkpoint_sha256"].item()!=checkpoint_sha256 or source["activation_sha256"].item()!=activation_sha256:
            raise ValueError("The pools belong to a different visual checkpoint or physical activation.")
        if not np.array_equal(source["geometry"],[30,400,15,15]):raise ValueError("Conv3 geometry differs.")
        classes=source["classes"];levels=source["levels"]
        members={str(c):source[f"{c}_neuron_ids_0"] for c in classes}
        weights={str(c):source[f"{c}_weights_by_noise"] for c in classes}
        biases={str(c):source[f"{c}_bias_by_noise"] for c in classes}
    nominal=np.broadcast_to(np.asarray(noise,float),(len(first),))
    matches=np.isclose(nominal[:,None],levels[None,:],atol=1e-10,rtol=0)
    if not np.all(matches.sum(1)==1):raise ValueError("Use one of the registered noise levels .68/.74/.80/.86/.92.")
    noise_index=matches.argmax(1)
    events=np.zeros((len(first),30,len(classes)),dtype=float)
    background=np.zeros((len(first),len(classes)),dtype=float)
    for c,name in enumerate(classes):
        name=str(name)
        if (weights[name]<0).any() or (biases[name]<0).any():raise ValueError("Expected nonnegative pool weights and biases.")
        for level in range(len(levels)):
            rows=np.flatnonzero(noise_index==level)
            support=weights[name][level]>0
            neurons=members[name][support];coefficient=weights[name][level,support]
            if np.any((neurons<0)|(neurons>=90000)):raise ValueError("Invalid physical neuron identifier.")
            background[rows,c]=biases[name][level]
            values=first[np.ix_(rows,neurons)]
            for bin_index in range(1,31):events[rows,bin_index-1,c]=(values==bin_index)@coefficient
    prefix=background[:,None,:]+np.cumsum(events,axis=1)
    final=prefix[:,-1]
    return dict(classes=classes,noise=nominal,weighted_first_event_by_bin=events,
        nonnegative_class_bias=background,nonnegative_final_input=final,
        human_choice_probability=softmax(final),prefix_choice_probability=softmax(prefix),
        checkpoint_sha256=np.array(checkpoint_sha256),activation_sha256=np.array(activation_sha256),
        units=np.array("Dimensionless weighted event affinity and softmax choice probability. Prefix probabilities are not fitted DT/RT predictions."))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--weights",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    noise=parser.add_mutually_exclusive_group(required=True)
    noise.add_argument("--noise-level",type=float)
    noise.add_argument("--noise-csv",type=Path,help="Ordered CSV with a noise column; other fields ignored.")
    args=parser.parse_args();level=args.noise_level
    if args.noise_csv:
        with args.noise_csv.open(encoding="utf-8-sig",newline="") as stream:level=np.array([float(row["noise"]) for row in csv.DictReader(stream)])
    with np.load(args.input,allow_pickle=False) as source:
        result=apply_choice_pools(source["first_bin"],args.weights,level,
            checkpoint_sha256=source["checkpoint_sha256"].item(),activation_sha256=source["activation_sha256"].item())
    args.output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.output,**result)
