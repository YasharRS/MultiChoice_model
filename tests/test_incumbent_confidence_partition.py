from copy import deepcopy
from collections import Counter
from tools.refine_incumbent_confidence import partition


def test_whole_sources_balanced_and_partition_independent_of_outcomes():
    rows=[dict(source_id=f'class{c}/source{i}',label=c,noise_level=noise,repeat=repeat,choice=0,L_s=.1,gap_hz=10.)
          for c in range(4) for i in range(28) for noise in (.68,.74,.8,.86,.92) for repeat in (0,1)]
    split=partition(rows)
    for c in range(4):
        counts=Counter(f for s,f in split.items() if s.startswith(f'class{c}/'))
        assert [counts[f] for f in range(5)]==[6,6,6,5,5]
    changed=deepcopy(rows)
    for r in changed:r.update(choice=3,L_s=2.,gap_hz=100.)
    assert partition(changed)==split and len(split)==112
