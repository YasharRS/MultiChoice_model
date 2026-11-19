import importlib.util,unittest
from pathlib import Path
P=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart/tools/fit_shared_W0_cow_native_residual.py')
spec=importlib.util.spec_from_file_location('proposal_contract',P);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

def fixture():
    samples=[dict(source_id='source',noise_level=.92,label=0)]
    target=dict(images=1,observations=1,image_metadata={'0':['source',.92,0]})
    human=[dict(vision_sample_index='0',subject_id='person',choice_vision='1',task='4class',valid_choice='True',valid_DT='True',trial_id='one',source_id='source',noise_level='.92',true_label_vision='0')]
    native=[dict(index=0,repeat=r,choice=0,tie=False,timeout=False,source_id='source',noise_level=.92,label=0) for r in range(3)]
    return samples,target,native,human

class Contract(unittest.TestCase):
    def test_manual_signed_choice_residual(self):
        y,h,n,c=m.build_residual(*fixture());self.assertAlmostEqual(float(y[0]),1/3);self.assertEqual(c['native_paths'],3)
    def test_timeouts_are_not_imputed_choices(self):
        args=list(fixture())
        for row in args[2]:row.update(choice=-1,timeout=True)
        y,h,n,c=m.build_residual(*args);self.assertEqual(float(n.sum()),0.);self.assertEqual(float(y[0]),.25);self.assertEqual(c['undefined_native_paths_kept'],3)
    def test_duplicate_native_repeat_rejected(self):
        args=list(fixture());args[2][2]=dict(args[2][0])
        with self.assertRaises(AssertionError):m.build_residual(*args)
    def test_misaligned_original_image_rejected(self):
        args=list(fixture());args[3][0]['source_id']='other'
        with self.assertRaises(AssertionError):m.build_residual(*args)
    def test_duplicate_person_trial_rejected(self):
        args=list(fixture());args[1]['observations']=2;args[3].append(dict(args[3][0]))
        with self.assertRaises(AssertionError):m.build_residual(*args)

if __name__=='__main__':unittest.main()
