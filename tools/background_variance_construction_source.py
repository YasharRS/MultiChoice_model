"""Exact source guard for constructing external connections once.

No original Wang file is edited. Only the declared constant background-jump
parameterization may differ in the new complete graph builder. Original active
pathway names and per-synapse arithmetic are preserved, including tie ordering.
"""
import ast
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def derive_function(original):
    tree = ast.parse(original)
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                 and n.name == "build_tunable_network"]
    if len(functions) != 1:
        raise ValueError("Exactly one original full graph builder is required")
    value = ast.get_source_segment(original, functions[0])
    original_loop = '''        syn = add(label+"_connection", br.Synapses(src, target, on_pre=expression,
                  namespace=namespace, name="wang_external*"))
        syn.connect(j="i")'''
    constructed_loop = '''        background = label in ("background_e", "background_i")
        syn = add(label+"_connection", br.Synapses(src, target,
                  model="w : 1 (constant)" if background else "",
                  on_pre="gea_post += w" if background else expression,
                  namespace=namespace, name="wang_external0_"+label+"*" if background else "wang_external_2*"))
        syn.connect(j="i")
        if background:
            syn.w = 2.1/25 if label == "background_e" else 1.62/20'''
    changes = (
        ("def build_tunable_network(", "def build_variable_background_base("),
        (original_loop, constructed_loop),
    )
    for old, new in changes:
        if value.count(old) != 1:
            raise ValueError("Original construction point changed: " + old)
        value = value.replace(old, new)
    return value


def verify_source():
    original = (ROOT / "decision/tunable.py").read_text(encoding="utf-8")
    actual = (ROOT / "decision/variable_background_graph.py").read_text(encoding="utf-8")
    expected_imports = ast.parse(
        "from pathlib import Path\nfrom .config import WangConfig\n"
        "from .inputs import RateSchedule\nfrom .model import _rate_array\n"
        "from .tunable import CircuitParameters,TunableNetwork\n").body
    tree = ast.parse(actual)
    body = list(tree.body)
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        body.pop(0)
    expected = ast.Module(body=expected_imports + ast.parse(derive_function(original)).body,
                          type_ignores=[])
    if ast.dump(ast.Module(body=body, type_ignores=[])) != ast.dump(expected):
        raise ValueError("Undeclared change to graph construction or neural equations")
    return dict(
        status="verified_exact_declared_construction",
        original_sha256=hashlib.sha256((ROOT / "decision/tunable.py").read_bytes()).hexdigest(),
        new_sha256=hashlib.sha256((ROOT / "decision/variable_background_graph.py").read_bytes()).hexdigest(),
        differential_recurrent_schedule_refractory_unchanged=True,
        external_connections_constructed_once=True,
        equivalence_scope="Original per-synapse jump variables and active pathway names, with no removed/queued Synapses",
        CUDA_execution_verified=False,
    )
