import importlib.util,unittest
from pathlib import Path
from decision.config import WangConfig
source=Path(__file__).with_name('review_W0_variance_proposal_and_CPU_03.py')
spec=importlib.util.spec_from_file_location('_variance_fixture_config',source)
review=importlib.util.module_from_spec(spec);spec.loader.exec_module(review)


class FixtureConfig(unittest.TestCase):
    def config(self):return WangConfig(4,batch_size=2,total_neurons=4000,duration_ms=12.,stim_on_ms=1.,stim_off_ms=10.).to_dict()
    def test_derived_geometry_round_trip(self):
        value=self.config();self.assertEqual(review.fixture_config(value).to_dict(),value)
    def test_wrong_derived_size_rejected(self):
        value=self.config();value['n_e']+=1
        with self.assertRaises(AssertionError):review.fixture_config(value)
    def test_unknown_or_missing_metadata_rejected(self):
        for mode in ('extra','missing'):
            value=self.config()
            if mode=='extra':value['unregistered_field']=7
            else:value.pop('n_e')
            with self.assertRaises(AssertionError):review.fixture_config(value)
    def test_changed_explicit_geometry_with_old_derived_counts_rejected(self):
        value=self.config();value['total_neurons']=2000
        with self.assertRaises(AssertionError):review.fixture_config(value)


if __name__=='__main__':unittest.main()
