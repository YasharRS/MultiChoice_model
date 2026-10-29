"""TRAIN-only class assignment of channels, followed by mean population evidence."""
from dataclasses import dataclass
import json
from .data import fingerprint


def _events(events):
    import numpy as np
    a = np.asarray(events)
    if a.ndim != 3 or a.shape[1:] != (30,400) or not np.isfinite(a).all() or np.any(a < 0) or np.any(a != np.floor(a)):
        raise ValueError("Expected nonnegative integer events [N,30,400]")
    return a


@dataclass
class PoolingModel:
    classes: tuple
    method: str
    channel_class: list
    positive_scale95: float
    fit_manifest: dict

    def transform(self,events):
        import numpy as np
        a = _events(events)
        a = a.astype(np.float64) if self.method == "sum" else (a > 0).astype(np.float64)
        assignments = np.asarray(self.channel_class)
        return np.stack([a[:,:,assignments == k].mean(axis=-1) for k in range(len(self.classes))],axis=-1)

    def gain_hz(self,multiplier=1.,base_rate_hz=40.):
        return float(base_rate_hz*multiplier/self.positive_scale95)

    def to_dict(self):
        return dict(schema="frozen_event_pooling_v1",classes=list(self.classes),method=self.method,
                    channel_class=self.channel_class,positive_scale95=self.positive_scale95,fit_manifest=self.fit_manifest)

    def to_json(self):
        return json.dumps(self.to_dict(),sort_keys=True,allow_nan=False)

    @classmethod
    def from_json(cls,value):
        data = json.loads(value) if isinstance(value,str) else dict(value)
        if data.pop("schema") != "frozen_event_pooling_v1":
            raise ValueError("Wrong pooling model schema")
        data["classes"] = tuple(data["classes"])
        model = cls(**data)
        import numpy as np
        labels = np.asarray(model.channel_class)
        if (model.method not in ("sum","globalmax") or labels.shape != (400,)
                or np.any((labels < -1) | (labels >= len(model.classes)))
                or any(not np.any(labels == k) for k in range(len(model.classes)))
                or not np.isfinite(model.positive_scale95) or model.positive_scale95 <= 0):
            raise ValueError("Invalid pooling model")
        return model


def fit_pooling(events,labels,classes,method,source_ids,provenance):
    import numpy as np
    a = _events(events)
    labels = np.asarray(labels)
    classes = tuple(classes)
    if method not in ("sum","globalmax") or labels.shape != (len(a),) or len(source_ids) != len(a):
        raise ValueError("Bad pooling method or fit row alignment")
    if len(set(source_ids)) != len(source_ids) or np.any((labels < 0) | (labels >= len(classes))):
        raise ValueError("Fit rows must have unique source IDs and valid labels")
    encoded = a.astype(np.float64) if method == "sum" else (a > 0).astype(np.float64)
    total = encoded.sum(axis=1)
    if any(not np.any(labels == k) for k in range(len(classes))):
        raise ValueError("Every class needs clean TRAIN examples")
    means = np.stack([total[labels == k].mean(axis=0) for k in range(len(classes))])
    maximum = means.max(axis=0)
    unique = (means == maximum).sum(axis=0) == 1
    assignments = np.where(unique & (maximum > 0),means.argmax(axis=0),-1)
    if any(not np.any(assignments == k) for k in range(len(classes))):
        raise ValueError("Empty class population after tie/all-zero exclusion")
    manifest = dict(source_ids=list(source_ids),labels=labels.astype(int).tolist(),classes=list(classes),
                    provenance=provenance,row_count=len(a),source_ids_sha256=fingerprint(list(source_ids)),
                    pool_channel_counts=[int(np.sum(assignments == k)) for k in range(len(classes))],
                    excluded_channels=int(np.sum(assignments < 0)),selection="unique highest clean-TRAIN mean total activation",
                    reduction="mean across assigned channels, preserving each temporal bin")
    model = PoolingModel(classes,method,assignments.astype(int).tolist(),1.,manifest)
    evidence = model.transform(a)
    positive = evidence[evidence > 0]
    if not len(positive):
        raise ValueError("No positive pooled TRAIN evidence")
    model.positive_scale95 = float(np.quantile(positive,.95))
    return model
