"""Apply delivered Conv3 pools to first-event bins without true-class labels.

Requires NumPy only. The checkpoint and physical activation hashes must match
the selected K8 model. Temporal bins are ordered indices, not milliseconds.
"""
from argparse import ArgumentParser
import csv
from pathlib import Path

import numpy as np


def apply_pools(first_bin, weights_path, *, checkpoint_sha256, activation_sha256,
                noise=None, mode="noise_specific"):
    first = np.asarray(first_bin)
    if first.ndim != 2 or first.shape[1] != 90000 or first.dtype != np.uint8 or (first>30).any():
        raise ValueError("Expected uint8 first_bin shaped (N,90000), with 0=silent and 1..30=first event.")
    with np.load(weights_path, allow_pickle=False) as archive:
        if archive["checkpoint_sha256"].item()!=checkpoint_sha256 or archive["activation_sha256"].item()!=activation_sha256:
            raise ValueError("Pools belong to a different checkpoint or physical activation.")
        if not np.array_equal(archive["geometry"], [30,400,15,15]):
            raise ValueError("Unexpected Conv3 geometry.")
        classes, levels = archive["classes"], archive["levels"]
        members = {str(name):archive[f"{name}_neuron_ids_0"] for name in classes}
        weights = {str(name):archive[f"{name}_weights_by_noise"] for name in classes}
    if mode not in ("noise_specific", "uniform_union"):
        raise ValueError("mode must be noise_specific or uniform_union.")
    noise = None if noise is None else np.broadcast_to(np.asarray(noise,dtype=float),(len(first),))
    if mode=="noise_specific" and noise is None:
        raise ValueError("The noise-specific readout needs a scalar or length-N noise level; class labels are never inputs.")
    assignments = np.zeros(len(first), dtype=int)
    if mode=="noise_specific":
        valid=np.isclose(noise[:,None],levels[None,:],rtol=0,atol=1e-10)
        if not np.all(valid.sum(1)==1):
            raise ValueError("Noise must be one of .68, .74, .80, .86, .92.")
        assignments=valid.argmax(1)
    counts=np.zeros((len(first),30,len(classes)),dtype=np.uint16)
    fraction=np.zeros_like(counts,dtype=np.float64)
    for head,name in enumerate(classes):
        name=str(name)
        for level in (range(len(levels)) if mode=="noise_specific" else (0,)):
            indices=np.flatnonzero(assignments==level) if mode=="noise_specific" else np.arange(len(first))
            if not len(indices):
                continue
            group=members[name]
            if mode=="noise_specific":
                coefficients=weights[name][level]
                group=group[coefficients>0]
                if not len(group) or not np.allclose(coefficients[coefficients>0],1./len(group),rtol=0,atol=1e-12):
                    raise ValueError("Unexpected nonuniform or empty pool weights.")
            values=first[np.ix_(indices,group)].astype(np.int32)
            offsets=31*np.arange(len(indices),dtype=np.int32)[:,None]
            binned=np.bincount((values+offsets).ravel(),minlength=len(indices)*31).reshape(len(indices),31)[:,1:]
            counts[indices,:,head]=binned
            fraction[indices,:,head]=binned/len(group)
    return dict(classes=classes,first_event_counts=counts,fraction_by_bin=fraction,
                score_fraction=fraction.sum(1), mode=np.array(mode),
                checkpoint_sha256=np.array(checkpoint_sha256),activation_sha256=np.array(activation_sha256))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,required=True,help="NPZ with first_bin, checkpoint_sha256, activation_sha256.")
    parser.add_argument("--weights",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--mode",choices=("noise_specific","uniform_union"),default="noise_specific")
    noise=parser.add_mutually_exclusive_group()
    noise.add_argument("--noise-level",type=float)
    noise.add_argument("--noise-csv",type=Path,help="Ordered CSV with noise column; other columns are ignored.")
    args=parser.parse_args()
    supplied_noise=args.noise_level
    if args.noise_csv:
        with args.noise_csv.open(encoding="utf-8-sig",newline="") as stream:
            supplied_noise=np.array([float(row["noise"]) for row in csv.DictReader(stream)])
    with np.load(args.input,allow_pickle=False) as archive:
        result=apply_pools(archive["first_bin"],args.weights,
            checkpoint_sha256=archive["checkpoint_sha256"].item(),activation_sha256=archive["activation_sha256"].item(),
            noise=supplied_noise,mode=args.mode)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.output,**result)
