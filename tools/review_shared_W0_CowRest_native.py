"""Explicit W0 shape/identity adaptation of the unchanged approved raw auditor."""
import hashlib,inspect
from pathlib import Path
from types import SimpleNamespace
from tools import review_shared_rank_one_wang_native as parent
from tools import shared_W0_CowRest_input as exported
from tools.shared_W0_CowRest_input import require,pin,checked,read,digest,encoded,load_export

PARENT_SHA256='f21ba5d6b83267a5eb654d93a7b2d58a410bbf7d2a041a4a75b457cbbe24504c'
assert hashlib.sha256(Path(parent.__file__).read_bytes()).hexdigest()==PARENT_SHA256
namespace=dict(vars(parent),__file__=__file__)
ADAPTED_FUNCTION_SOURCES={}
for name in ['verify_python_overlay','arm_identities','verify_streams','raw_trial_core']:
    source=inspect.getsource(getattr(parent,name))
    for before,after in [('"3class"','"4class"'),('540','720'),('range(27)','range(36)'),
        ('zero_gain_spec(3)','zero_gain_spec(4)'),('class_gain_spec"],3)','class_gain_spec"],4)'),
        ('tools/shared_rank_one_wang_native.py','tools/shared_W0_CowRest_wang_native.py'),
        ('shared_K3_connector_request.json','shared_W0_CowRest_connector_request.json'),
        ('K3 rank-one','W0 CowRest'),('All27 DATA','All36 DATA')]:source=source.replace(before,after)
    compile(source,__file__+':'+name,'exec');ADAPTED_FUNCTION_SOURCES[name]=source
    exec(compile(source,__file__+':'+name,'exec'),namespace)
verify_python_overlay=namespace['verify_python_overlay']
arm_identities=namespace['arm_identities']
verify_streams=namespace['verify_streams']
raw_trial_core=namespace['raw_trial_core']
