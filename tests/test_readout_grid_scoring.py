import numpy as np
import pytest
from tools.score_wang_readout_grid import fold_choice_scores
from behavioral.pilot.observation import make_target,make_native,summary_distance


def fixture():
    human=[];native=[];sources={};subjects={str(s):s%5 for s in range(20)}
    for label in range(3):
        for source_index in range(5):
            source=f'{label}/{source_index}';sources[source]=source_index
            for noise in (.68,.74,.8,.86,.92):
                for subject in subjects:
                    human.append(dict(subject_id=subject,source_id=source,true_label_vision=label,choice_vision=label,
                        noise_level=noise,correct=True,decision_time_s=1.,reaction_time_s=2.,confidence_0_100=70.))
                for repeat in range(2):native.append(dict(source_id=source,label=label,noise_level=noise,choice=label,
                    tie=False,timeout=False,L_s=.5,gap_hz=10.))
    correct=np.array([r['choice'] for r in native],dtype=np.int16)
    choices=np.stack([correct,np.full(len(native),-1,dtype=np.int16),(correct+1)%3])
    return human,native,choices,{'source':sources,'subject':subjects}


def test_vectorized_choice_ranking_matches_registered_scoring_for_every_fold():
    human,rows,choices,maps=fixture();ties=np.zeros_like(choices,bool)
    scores,records=fold_choice_scores(human,rows,choices,ties,3,maps)
    np.testing.assert_allclose(scores,[0,1,1],atol=1e-14)
    for record in records:
        kind,fold=record['grouping'],record['fold'];field='source_id' if kind=='source' else 'subject_id'
        held=[r for r in human if maps[kind][r[field]]==fold]
        for view,values in enumerate(choices):
            derived=[dict(r,choice=int(c),timeout=c<0,L_s=None if c<0 else .5,gap_hz=None if c<0 else 10.)
                     for r,c in zip(rows,values) if kind=='subject' or maps[kind][r['source_id']]==fold]
            target=make_target(held,3);native=make_native(derived,3)
            expected=summary_distance(target,native.groups,native.matrix,{})['choice_jsd']
            assert record['choice_jsd'][view]==pytest.approx(expected,abs=1e-14)


def test_readout_views_cannot_smuggle_an_extra_population_or_misalign_rows():
    human,rows,choices,maps=fixture();bad=choices.copy();bad[0,0]=3
    with pytest.raises(ValueError,match='population indices'):fold_choice_scores(human,rows,bad,np.zeros_like(bad,bool),3,maps)
    with pytest.raises(ValueError,match='alignment'):fold_choice_scores(human,rows,choices[:,:-1],np.zeros_like(choices[:,:-1],bool),3,maps)
