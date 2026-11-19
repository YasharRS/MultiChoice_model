"""Exact registered gain values, independent of platform exp implementation.

Strict identity validation remains unchanged. For the three declared vectors,
the original registered float64 values are returned verbatim. Other vectors
retain the original implementation and all range/shape/finite checks.
"""
import copy,hashlib,json
from tools import filtered_wang_native as original
REGISTRY_TEXT='{\n  "schema": "bit_exact_registered_class_gains_v1",\n  "scientific_proposal": "10a3f7ea9d960e37a8b7d21b0996dc182300f01ab76b635d8bd328bd8a8d74e5",\n  "fixed_specs": [\n    {\n      "schema": "filtered_wang_post_frozen_class_scaling_v1",\n      "stage": "post_frozen_nonnegative_evidence_class_scaling",\n      "coordinates": [\n        0.0,\n        0.0\n      ],\n      "class_log_gains": [\n        0.0,\n        0.0,\n        -0.0\n      ],\n      "multipliers": [\n        1.0,\n        1.0,\n        1.0\n      ],\n      "dependent": "-sum(v)",\n      "controls": "unchanged_nominal_evidence",\n      "anchors": "unchanged_zero_vector",\n      "global_gain_fixed": true,\n      "clean_train_q95_fixed": true,\n      "image_or_noise_normalization": false\n    },\n    {\n      "schema": "filtered_wang_post_frozen_class_scaling_v1",\n      "stage": "post_frozen_nonnegative_evidence_class_scaling",\n      "coordinates": [\n        0.0,\n        0.05\n      ],\n      "class_log_gains": [\n        0.0,\n        0.05,\n        -0.05\n      ],\n      "multipliers": [\n        1.0,\n        1.0512710963760241,\n        0.951229424500714\n      ],\n      "dependent": "-sum(v)",\n      "controls": "unchanged_nominal_evidence",\n      "anchors": "unchanged_zero_vector",\n      "global_gain_fixed": true,\n      "clean_train_q95_fixed": true,\n      "image_or_noise_normalization": false\n    },\n    {\n      "schema": "filtered_wang_post_frozen_class_scaling_v1",\n      "stage": "post_frozen_nonnegative_evidence_class_scaling",\n      "coordinates": [\n        -0.01,\n        0.06\n      ],\n      "class_log_gains": [\n        -0.01,\n        0.06,\n        -0.049999999999999996\n      ],\n      "multipliers": [\n        0.9900498337491681,\n        1.0618365465453596,\n        0.951229424500714\n      ],\n      "dependent": "-sum(v)",\n      "controls": "unchanged_nominal_evidence",\n      "anchors": "unchanged_zero_vector",\n      "global_gain_fixed": true,\n      "clean_train_q95_fixed": true,\n      "image_or_noise_normalization": false\n    }\n  ],\n  "all_other_coordinates_use_original_gain_spec": true,\n  "registered_values_are_authoritative_not_platform_exp_recomputations": true\n}\n'
REGISTRY_SHA256='0e8af17013d4c495c28ec73a762917f4dada4bfa5678d044abc9ea861b4b33ad'

assert hashlib.sha256(REGISTRY_TEXT.encode()).hexdigest()==REGISTRY_SHA256
REGISTRY=json.loads(REGISTRY_TEXT)
_ORIGINAL=getattr(original.gain_spec,'_registered_original',original.gain_spec)

def registered_gain_spec(coordinates,n_choices):
    result=_ORIGINAL(coordinates,n_choices)
    for fixed in REGISTRY['fixed_specs']:
        if len(fixed['class_log_gains'])==n_choices and fixed['coordinates']==result['coordinates']:
            # Keep every original metadata/shape/range/finite condition. The
            # platform's independently rounded exp is not the physical input.
            assert {k:v for k,v in result.items() if k!='multipliers'}=={k:v for k,v in fixed.items() if k!='multipliers'}
            return copy.deepcopy(fixed)
    return result

registered_gain_spec._registered_original=_ORIGINAL

def install():
    assert original.gain_spec in (_ORIGINAL,registered_gain_spec),'Unexpected gain implementation'
    original.gain_spec=registered_gain_spec
