from pathlib import Path
import numpy as np
import pandas as pd
import pymupdf as pdf
D=Path(__file__).resolve().parent
def table(s):return pd.read_csv(D/(s+'.csv'))
m=table('integrated_35')
t=table('profiles')
c=table('channels')
d=table('images')
assert len(m)==35 and len(d)==1260 and len(t)==3150 and len(c)==28140
assert not m.isna().any().any()
assert len(table('validation'))==35
key=['task','category','replacement_pct']
assert d.groupby(key).size().eq(36).all()
assert d.groupby(['task','source_id']).size().eq(5).all()
for j in (1,2,3):
    for metric,bin_number in [('early_pct',5),('active_pct',30)]:
        expected=m.set_index(key).sort_index()[f'L{j}_'+metric]
        line=t[(t.layer==j)&(t.bin==bin_number)].set_index(key).sort_index().cumulative_pct
        channel=c[c.layer==j].groupby(key)[metric].mean()
        for x in [line,channel]:
            assert expected.index.equals(x.index)
            np.testing.assert_allclose(expected,x,rtol=0,atol=1e-6)
with pdf.open(D/'R10_layers.pdf') as doc:
    assert len(doc)==3
    for i,p in enumerate(doc):
        assert not p.get_images()
        assert all('Arial' in f[3] and doc.extract_font(f[0])[3] for f in p.get_fonts())
        np.testing.assert_allclose([p.rect.width*25.4/72,p.rect.height*25.4/72],[173.8,[181,209,181][i]],atol=.01)
print('Verified condition, temporal and channel tables and three vector pages.')
