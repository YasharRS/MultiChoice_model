"""Reproduce the CUDA error in Brian's standalone frontend before integration."""

from argparse import ArgumentParser
from dataclasses import fields
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from decision import goal43_recurrence as old, goal43_recurrence_arguments_corrected as corrected
from decision.config import WangConfig
from decision.inputs import RateSchedule
from decision.tunable import TunableNetwork
from decision.validation import deterministic_replay
from tools.verify_goal43_t11_recurrence_arguments import CIRCUIT, expected_vectors, require, verify_source
from tools.validate_goal43_t11_recurrence_switch import OUT, save_new
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind


STANDALONE_ERROR = "Cannot retrieve the values of state variables in standalone code before the simulation has been run."


def run_case(batch):
    import brian2 as br
    from brian2.core.variables import VariableView
    from brian2.input.timedarray import TimedArray

    cfg = (WangConfig(3,batch_size=1,duration_ms=10.,stim_on_ms=1.,stim_off_ms=9.,seed=2026110201)
           if batch==1 else WangConfig(3,batch_size=20,seed=2026110201,stim_on_ms=50.,stim_off_ms=1050.))
    ticks = int(round(cfg.duration_ms/cfg.dt_ms))
    tape = deterministic_replay(cfg)[0] if batch==1 else None
    rates = np.zeros((ticks,batch,3),dtype=np.float64)
    if batch==20:
        rates[500:10500] = np.arange(60,dtype=float).reshape(20,3)/10.
    schedule = RateSchedule(rates)
    result = {}
    with TemporaryDirectory(dir=OUT.parent,prefix="g43-standalone-") as scratch:
        try:
            model = corrected.build(cfg,CIRCUIT,backend="cpp_standalone",replay=tape,
                                    monitor_state=batch==1,stimulus_rates_hz=schedule,build_directory=scratch)
            model.run()
            br.device.build(directory=scratch,compile=False,run=False)
            prior = old.SwitchedNetwork(**{f.name:getattr(model,f.name) for f in fields(TunableNetwork)})
            for arm in ("ON","OFF"):
                try:
                    prior.run_arm_args(schedule,CIRCUIT,arm)
                except NotImplementedError as error:
                    require(str(error)==STANDALONE_ERROR,"Different old standalone failure")
                else:
                    raise ValueError("Old standalone failure was not reproduced")
                args = model.run_arm_args(schedule,CIRCUIT,arm)
                expected = expected_vectors(model,arm)
                found = set()
                for key,value in args.items():
                    if isinstance(key,TimedArray):
                        _,_,_,array = br.device._prepare_timed_array_run_arg(key,value)
                        np.testing.assert_array_equal(array,schedule.packed(cfg))
                    else:
                        require(isinstance(key,VariableView),"Unexpected runtime argument type")
                        name,_,_,array = br.device._prepare_variableview_run_arg(key,value)
                        require(name in expected and name not in found,"Unexpected runtime argument identity")
                        np.testing.assert_array_equal(array,np.asarray(expected[name]))
                        found.add(name)
                require(found==set(expected),"Incomplete corrected standalone argument map")
                result[arm]=dict(old_error=STANDALONE_ERROR,actual_variable_arrays=len(found),sensory_shape=list(schedule.packed(cfg).shape))
        finally:
            br.device.reinit()
    return result


def verify(output):
    import brian2 as br

    path=output.resolve()
    require(path.parent==OUT.resolve() and not path.exists() and br.__version__=="2.10.1",
            "Use the compatible exact Brian2 runtime and a fresh receipt")
    original,repaired=verify_source()
    return save_new(path,dict(schema="goal43_t11_exact_standalone_frontend_repair_v1",
        status="verified_exact_remote_failure_mechanism_in_standalone_frontend",
        original_source=original,corrected_source=repaired,verification_source=bind(__file__),
        backend="cpp_standalone_no_compilation_or_integration",brian2=br.__version__,numpy=np.__version__,
        cases={str(n):run_case(n) for n in (1,20)},cuda_verified=False,held_outcomes_opened=False,recorded_at=now()))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True,type=Path)
    print(verify(parser.parse_args().output))
