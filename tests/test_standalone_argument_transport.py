"""CPU/mock transport tests; no simulated GPU or behavioral-fit claim."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import brian2 as br
from brian2.core.variables import VariableView
from brian2.devices.cpp_standalone.device import CPPStandaloneDevice
from decision.recurrence_ablation import RecurrenceCircuit
from decision.standalone_arguments import prepare_case_safe_arguments
from decision.standalone_argument_readback import run_verified_argument_transport
from tools.review_standalone_readback import verify_receipt

ROOT=Path(__file__).resolve().parents[1]


class TransportTest(unittest.TestCase):
    def test_packed_schedule_and_actual_switch_readback(self):
        base=ROOT.parent/'work/transport_unit_tests';base.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as name:
            root=Path(name).resolve();self.assertTrue(root.is_relative_to(base.resolve()))
            br.start_scope();br.prefs.codegen.target='numpy'
            e=br.NeuronGroup(3200,'fit_recurrent_E:1 (constant)\nfit_recurrent_I:1 (constant)',name='wang_e_io')
            i=br.NeuronGroup(800,'fit_recurrent_E:1 (constant)\nfit_recurrent_I:1 (constant)',name='wang_i_io')
            rates=np.zeros((10,2,3));rates[2:8,:,0]=40.
            packed=np.concatenate((rates,np.zeros((10,2,1))),axis=2).reshape(10,8)
            tape=br.TimedArray(packed*br.Hz,dt=.1*br.ms)
            args={e.fit_recurrent_E:np.r_[np.ones(1600),np.zeros(1600)],
                e.fit_recurrent_I:np.r_[np.ones(1600),np.zeros(1600)],
                i.fit_recurrent_E:np.r_[np.ones(400),np.zeros(400)],
                i.fit_recurrent_I:np.r_[np.ones(400),np.zeros(400)],tape:packed*br.Hz}
            class Mock(CPPStandaloneDevice):
                def run(self,run_args,**kwargs):
                    keys={k.group_name+'.'+k.name:k for k in args if isinstance(k,VariableView)}
                    directory=Path(self.project_dir)/'static_arrays'
                    exact_names={p.name for p in directory.iterdir()}
                    for arg in run_args:
                        variable,value=arg.split('=',1)
                        if Path(value).name not in exact_names:raise ValueError('Linux-style case-sensitive lookup failed')
                        if variable in keys:
                            key=keys[variable];key.variable.set_value(np.fromfile(Path(self.project_dir)/value,dtype=key.dtype))
            device=Mock();device.project_dir=str(root/'project')
            run_verified_argument_transport(device,args,receipt_path=root/'arguments.json',results_directory='mock')
            class Inventory:
                def get(self,path):return root/path
                def json(self,path):return json.loads((root/path).read_text())
            params=[RecurrenceCircuit().to_dict(),RecurrenceCircuit(recurrent_E_switch=0.,recurrent_I_switch=0.).to_dict()]
            proof=verify_receipt(Inventory(),'arguments.json',params,rates)
            self.assertTrue(proof['passed']);self.assertEqual(proof['variable_arrays'],4)
            with self.assertRaises(ValueError):verify_receipt(Inventory(),'arguments.json',params,rates+1.)
            wrong=root/'arguments.readback.npz';wrong.write_bytes(b'invalid')
            with self.assertRaises(ValueError):verify_receipt(Inventory(),'arguments.json',params,rates)

    def test_no_missing_unit_silently_passes(self):
        base=ROOT.parent/'work/transport_unit_tests';base.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as name:
            root=Path(name).resolve();self.assertTrue(root.is_relative_to(base.resolve()))
            br.start_scope();g=br.NeuronGroup(2,'tau:second (constant)',name='wang_unit_test')
            device=CPPStandaloneDevice();device.project_dir=str(root/'project')
            with self.assertRaises(br.DimensionMismatchError):
                prepare_case_safe_arguments(device,{g.tau:np.array([20.,30.])},root/'bad.json')


if __name__=='__main__':unittest.main()
