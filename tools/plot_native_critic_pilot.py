"""Export the measured source0 TRAIN pilot; never label it a held/final fit."""
from pathlib import Path
import argparse,hashlib,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def plot(fits,output):
    fits,output=Path(fits).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every plot version')
    result=json.loads((fits/'result.json').read_text());proof=json.loads((fits/'TRAIN_verification.json').read_text())
    if proof['status']!='verified':raise ValueError('Independently reviewed TRAIN fit first')
    ref=json.loads(Path(result['reference_observer']['path']).read_text())['calibrations']['parametric']['training']
    new=json.loads(Path(result['candidate_observer']['path']).read_text())['calibrations']['parametric']['training']
    noise=sorted({c['noise_level'] for c in ref['curves']});output.mkdir(parents=True)
    fig,axes=plt.subplots(2,2,figsize=(10,6.6));colors=['#283b54','#8c8c8c','#d26924'];styles=['-','--','-']
    for ax,field,title in zip(axes.ravel(),('accuracy','DT','RT','C'),('Choice accuracy','Mean reported DT','Mean reported RT','Mean confidence')):
        series=[[],[],[]]
        for n in noise:
            indexes=[i for i,c in enumerate(ref['curves']) if c['noise_level']==n]
            if field=='accuracy':
                labels=np.array([ref['curves'][i]['label'] for i in indexes])
                for seq,key,record in zip(series,('human_response_matrix','native_response_matrix','native_response_matrix'),(ref,ref,new)):
                    seq.append(float(np.asarray(record[key])[indexes,labels].mean()*100))
            else:
                series[0].append(np.mean([ref['curves'][i]['human'][field] for i in indexes]))
                for seq,record in zip(series[1:],(ref,new)):seq.append(np.mean([record['curves'][i]['model'][field] for i in indexes]))
        for values,label,color,style in zip(series,('Human (20 people)','Reference Wang + reporter','New Wang + matched reporter'),colors,styles):
            ax.plot(np.array(noise)*100,values,style,color=color,label=label,marker='o',markersize=4,linewidth=1.7)
        ax.set_title(title,fontsize=11);ax.set_xlabel('Grey pixel noise (%)');ax.set_xticks(np.array(noise)*100);ax.grid(alpha=.18);ax.spines[['top','right']].set_visible(False)
        if field in ('accuracy','C'):ax.set_ylim(0,100);ax.set_ylabel('% correct' if field=='accuracy' else 'Confidence (0–100)')
        else:ax.set_ylim(0,max(max(v) for v in series)*1.1);ax.set_ylabel('Seconds')
    fig.suptitle('Four choices: source_0 TRAIN pilot, 34 images × 5 noise levels',fontsize=13,y=.98)
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=3,bbox_to_anchor=(.5,.045),frameon=False,fontsize=9)
    fig.text(.5,.015,'Actual paired R3; frozen SNN/connector. DT/RT/confidence include empirical calibration. No held result or fit acceptance.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.095,1,.95));fig.savefig(output/'TRAIN_pilot_means.png',dpi=160);fig.savefig(output/'TRAIN_pilot_means.pdf');plt.close(fig)
    def bind(p):return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    (output/'manifest.json').write_text(json.dumps(dict(source=bind(fits/'result.json'),independent_TRAIN_review=bind(fits/'TRAIN_verification.json'),renderer=bind(Path(__file__).resolve()),
        scope='Source0TRAIN34sourceimages/170noisyimages/3400humanobservations,3actualnativepaths/image. Classbalancedmeans; no confidenceintervals or held evaluation.',files=[bind(p) for p in output.iterdir() if p.is_file()],accepted_human_fit=False),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--fits',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();plot(a.fits,a.output)
