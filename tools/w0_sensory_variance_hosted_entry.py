"""Run the registered W0 sensory-variance pair with the unchanged full native worker."""
import inspect
from pathlib import Path
from tools import intrinsic_filtered_wang_hosted_entry as frozen
from tools import w0_sensory_variance_contract as contract

# All execution, technical replay, control, scheduling and retention statements
# remain the original entry's statements. Only the declared scientific contract
# and its complete identity replace the PRIMARY4-only contract.
_namespace=dict(vars(frozen),__file__=__file__,BINDING_SCHEMA=contract.BINDING_SCHEMA,
                validate_trials=contract.validate_trials,identity_extra=contract.identity_extra)
exec(compile(inspect.getsource(frozen.run),str(Path(__file__))+':pinned_execution','exec'),_namespace)
run=_namespace['run']
