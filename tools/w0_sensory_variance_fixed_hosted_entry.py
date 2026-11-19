"""Run the identical preregistered W0 experiment with its exact pair admitted."""
import inspect
from pathlib import Path
from tools import intrinsic_filtered_wang_hosted_entry as frozen
from tools import w0_sensory_variance_contract as contract
from tools.w0_sensory_variance_runtime_fix import RegisteredVarianceRunner

_namespace = dict(vars(frozen), __file__=__file__,
    BINDING_SCHEMA=contract.BINDING_SCHEMA, validate_trials=contract.validate_trials,
    identity_extra=contract.identity_extra, StagedNativeRunner=RegisteredVarianceRunner)
exec(compile(inspect.getsource(frozen.run), str(Path(__file__))+':exact_pair_executor', 'exec'), _namespace)
run = _namespace['run']
