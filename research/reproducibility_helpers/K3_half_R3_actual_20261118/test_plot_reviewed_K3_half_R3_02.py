"""Tiny synthetic plotting-statistic tests; no native bank or human data reads."""
import importlib.util,json,math,statistics,tempfile,unittest
from pathlib import Path
from unittest.mock import patch

SOURCE=Path(__file__).with_name('plot_reviewed_K3_half_R3_02.py')
spec=importlib.util.spec_from_file_location('_prepared_half_R3_plot',SOURCE)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def cells(draws,*,human=False,dt_center=None):
    output=[]
    for label in range(3):
        values=draws[label];field='person_means' if human else 'repeat_means'
        for noise in (.68,.74,.8,.86,.92):
            output.append(dict(label=label,noise_level=noise,
                accuracy=dict(mean=statistics.fmean(values),SEM=m.sem(values),**{field:list(values)}),
                DT=dict(mean=statistics.fmean(values) if dt_center is None else dt_center,SEM=m.sem(values),**{field:list(values)})))
    return output


class PlotStatisticTests(unittest.TestCase):
    def test_missing_review_is_normal_wait_without_bank_reads(self):
        with tempfile.TemporaryDirectory() as folder:
            absent=Path(folder)/'missing-review.json'
            with patch.object(m,'REVIEW',absent),patch.object(m,'read',side_effect=AssertionError('Must not read a bank')):
                self.assertIsNone(m.gate(absent))

    def test_pooled_native_SEM_keeps_between_class_covariance(self):
        native=cells([[.1,.2,.3],[.3,.2,.1],[.2,.2,.2]])
        result=m.aligned_summary(native,'accuracy',.68,None,human=False)
        self.assertAlmostEqual(result['mean'],.2)
        self.assertAlmostEqual(result['SEM'],0)
        self.assertTrue(all(abs(v-.2)<1e-12 for v in result['draws']))

    def test_human_pooled_SEM_uses_people_not_60independent_cells(self):
        values=[.25+.01*j for j in range(20)]
        human=cells([values,values,values],human=True)
        result=m.aligned_summary(human,'accuracy',.74,None,human=True)
        self.assertEqual(result['n'],20)
        self.assertAlmostEqual(result['SEM'],statistics.stdev(values)/math.sqrt(20))

    def test_scorer_DT_center_is_not_replaced_by_repeat_mean(self):
        native=cells([[1.1,1.2,1.3]]*3,dt_center=1.0)
        result=m.aligned_summary(native,'DT',.8,1,human=False)
        self.assertAlmostEqual(result['mean'],1.)
        self.assertAlmostEqual(result['mean_of_draw_means'],1.2)
        self.assertAlmostEqual(result['SEM'],.1/math.sqrt(3))

    def test_paired_SEM_uses_within_repeat_differences(self):
        reference=cells([[.1,.2,.3]]*3)
        candidate=cells([[.2,.3,.4]]*3)
        human=cells([[.3]*20]*3,human=True)
        data=dict(classes=['cow','dog','horse'],noise_levels=[.68,.74,.8,.86,.92],human=human,
            native=[dict(role='reference',cells=reference),dict(role='candidate',cells=candidate)])
        points,paired=m.summaries(data)
        self.assertEqual(len(points),120);self.assertEqual(len(paired),40)
        for row in paired:
            self.assertAlmostEqual(row['paired_repeat_SEM'],0.,places=12)
            self.assertAlmostEqual(row['mean_paired_repeat_difference'],10. if row['endpoint']=='accuracy' else 100.)
        self.assertTrue(all(p['n']==(20 if p['arm']=='human' else 3) for p in points))

    def test_fourth_repeat_or_missing_class_is_rejected(self):
        native=cells([[.1,.2,.3,.4]]*3)
        with self.assertRaises(AssertionError):m.aligned_summary(native,'DT',.68,None,human=False)
        native=cells([[.1,.2,.3]]*3)[:-5]
        with self.assertRaises(AssertionError):m.aligned_summary(native,'accuracy',.68,None,human=False)


if __name__=='__main__':unittest.main(verbosity=2)
