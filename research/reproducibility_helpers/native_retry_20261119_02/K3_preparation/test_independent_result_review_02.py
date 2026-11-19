import copy,importlib.util,unittest
from pathlib import Path
path=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project/output/filtered_wang_fit_20261118_01_independent/review_actual_K3_global_gain_R1_01.py')
s=importlib.util.spec_from_file_location('cowdog24p_review_under_test',path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)

def fixture():
    rows=[];metadata={};items=[]
    for i in range(540):
        label=i%3;noise=[.68,.74,.80,.86,.92][i%5];source=str(i//5)
        metadata[str(i)]=[source,noise,label];items.append(dict(index=i))
        rows.append(dict(repeat=0,index=i,native_seed=2026110201,slot=i%20,total_neurons=3000,
            geometry_sha256='geometry',native_protocol_sha256='protocol',source_id=source,noise_level=noise,label=label,
            choice=label,tie=False,timeout=False,L_s=.1))
    return rows,dict(image_metadata=metadata),dict(geometry=dict(geometry_sha256='geometry'),native_protocol=dict(protocol_sha256='protocol')),dict(repeats=[dict(repeat=0,seed=2026110201,batches=[items[i:i+20] for i in range(0,540,20)])])

class R1CoverageAndGuards(unittest.TestCase):
    def test_complete_paired_R1_is_valid(self):self.assertTrue(m.validate_R1_rows(*fixture()))
    def test_missing_or_duplicate_images_are_rejected(self):
        for mode in ('missing','duplicate'):
            rows,t,i,p=fixture();rows=rows[:-1] if mode=='missing' else rows[:-1]+[rows[0]]
            with self.assertRaises(AssertionError):m.validate_R1_rows(rows,t,i,p)
    def test_fresh_seed_cannot_be_labeled_repeat_zero(self):
        rows,t,i,p=fixture();rows[0]['native_seed']+=1
        with self.assertRaises(AssertionError):m.validate_R1_rows(rows,t,i,p)
    def test_wrong_physical_slot_is_rejected(self):
        rows,t,i,p=fixture();rows[0]['slot']=7
        with self.assertRaises(AssertionError):m.validate_R1_rows(rows,t,i,p)
    def test_wrong_geometry_or_protocol_is_rejected(self):
        for key,value in (('total_neurons',2000),('geometry_sha256','different'),('native_protocol_sha256','different')):
            rows,t,i,p=fixture();rows[0][key]=value
            with self.assertRaises(AssertionError):m.validate_R1_rows(rows,t,i,p)
    def test_decision_with_tie_or_timeout_is_rejected(self):
        for key in ('tie','timeout'):
            rows,t,i,p=fixture();rows[0][key]=True
            with self.assertRaises(AssertionError):m.validate_R1_rows(rows,t,i,p)
    def test_invalid_neural_clock_is_rejected(self):
        for value in (-.1,float('nan')):
            rows,t,i,p=fixture();rows[0]['L_s']=value
            with self.assertRaises(AssertionError):m.validate_R1_rows(rows,t,i,p)
    def test_lower_cost_cannot_hide_worse_bias(self):
        reference=dict(J=2.,metrics={g:.1 for g in m.GUARDS});candidate=copy.deepcopy(reference)
        candidate['J']=1.;candidate['metrics']['max_response_bias']=.11
        result=m.point_comparison(candidate,reference)
        self.assertTrue(result['actual_R1_J_improved']);self.assertFalse(result['all_five_point_guards_nonworse'])
    def test_equal_cost_is_not_improvement(self):
        reference=dict(J=2.,metrics={g:.1 for g in m.GUARDS});result=m.point_comparison(reference,reference)
        self.assertFalse(result['actual_R1_J_improved']);self.assertTrue(result['all_five_point_guards_nonworse'])
if __name__=='__main__':unittest.main()
