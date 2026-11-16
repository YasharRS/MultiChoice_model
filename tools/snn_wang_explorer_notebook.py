"""Readable notebook cells for the sealed SNN→Wang visual explorer."""
from __future__ import annotations
import json
from pathlib import Path
import textwrap


def cells():
    result=[]
    def md(text):
        result.append(dict(cell_type='markdown',metadata={},source=textwrap.dedent(text).strip()))
    def code(text):
        result.append(dict(cell_type='code',metadata={},source=textwrap.dedent(text).strip(),execution_count=None,outputs=[]))

    md(r"""
    # Inside the protected SNN → Wang models
    **وزن‌ها، فضای ویژگی، اتصال، ورودی و دینامیک تصمیم — سه‌کلاسه و چهارکلاسه**

    This notebook opens **saved, verified model data**. It does not train a model,
    change a fit, or simulate a new neural decision. All 35 example trajectories
    are actual saved full-circuit Wang executions, beside their exact original TEST JPEGs.

    **How to read it:** ① weights → ② Conv3 PCA/activity → ③ connection map →
    ④ image / raw evidence / TRAIN-scaled input / actual decision → ⑤ explanatory overlays.
    Run All, or change the task/image/channel in the final inspection cells.

    - **K3:** protected source-fold-0 human-TRAIN connector, contrast 0.25, native R1.
      Other folds of the behavioral pipeline may use their registered reference fallback.
    - **K4:** protected visual-TRAIN connector and fixed native R10 identity; repeat 0 is shown.
    - Neither model has passed every required human-fit endpoint. These are explanatory
      examples, not new accuracy estimates or a new best-model selection.
    - No subject-level human data are included. Example sources were selected by SHA rank,
      before inspecting outcomes; all five original noise levels are retained.
    """)
    md(r"""
    ## 0 · Load and check every file
    A compact private data capsule contains exact Conv tensors, cached first-spike
    summaries, frozen connector weights, original JPEGs, and measured population rates.
    SHA256 and model identities are checked before plotting. This notebook needs CPU only.
    """)
    code(r"""
    import os, json, hashlib, zipfile
    from pathlib import Path
    import numpy as np
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    from PIL import Image
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    from IPython.display import display, Markdown

    # Local execution is also supported without Kaggle credentials.
    local = os.environ.get('SNN_WANG_EXPLORER_DATA')
    if local:
        DATA = Path(local)
    else:
        expanded = [p.parent for p in Path('/kaggle/input').rglob('inventory.json')
                    if p.parent.name=='explorer_data']
        if expanded:
            assert len(expanded)==1, 'Attach only one explorer capsule version.'
            DATA=expanded[0]  # Kaggle normally expands the uploaded data ZIP.
        else:
            archives = list(Path('/kaggle/input').rglob('snn_wang_explorer_data.zip'))
            assert len(archives) == 1, 'Attach the private explorer data capsule.'
            unpack = Path('/kaggle/working/explorer_inputs')
            unpack.mkdir(exist_ok=True)
            with zipfile.ZipFile(archives[0]) as z:
                for member in z.infolist():
                    target = (unpack/member.filename).resolve()
                    assert target.is_relative_to(unpack.resolve()), 'Unsafe archive path'
                z.extractall(unpack)
            DATA = unpack/'explorer_data'
    OUT = Path(os.environ.get('SNN_WANG_EXPLORER_OUTPUT', '/kaggle/working/explorer_figures'))
    OUT.mkdir(parents=True, exist_ok=True)
    digest = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    inventory = json.loads((DATA/'inventory.json').read_text())
    for name, entry in inventory['files'].items():
        path = DATA/name
        assert path.stat().st_size == entry['bytes'] and digest(path) == entry['sha256'], name
    META = json.loads((DATA/'manifest.json').read_text())
    TASKS = ('3class','4class')
    ARR = {t: np.load(DATA/(t+'.npz'), allow_pickle=False) for t in TASKS}
    SAMPLES = {t: json.loads((DATA/(t+'_samples.json')).read_text()) for t in TASKS}
    COLORS = ['#008d96','#d98b00','#8e54a6','#426bb0']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
        'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white',
        'savefig.facecolor':'white','svg.fonttype':'none'})
    SAVED=[]
    def finish(fig, name):
        fig.savefig(OUT/(name+'.png'), dpi=145, bbox_inches='tight')
        fig.savefig(OUT/(name+'.svg'), bbox_inches='tight')
        SAVED.append(name)
        display(fig)
        plt.close(fig)
    print('SHA256 verified:', len(inventory['files']), 'files. No training or simulation.')
    for t in TASKS:
        s=META['tasks'][t]
        print(t, s['counts'], '\n checkpoint:', s['checkpoint_sha256'],
              '\n connector:', s['connection_supervision'], '\n native:', s['native_scope'])
    """)
    md(r"""
    ## Model pathway / مسیر مدل
    `Original image → frozen Conv1–3 → first events (30 × 400 × 15 × 15)`

    `→ disjoint 3 × 3 regional sums (30 × 3600) → causal cumulative events`

    `→ fixed TRAIN RMS and zero-anchored RFF (30 × 256) → learned W (256 × K)`

    `→ ReLU evidence → explicit contrast → one static TRAIN q95 scale → Poisson Hz → full Wang`

    This path uses **regional sum pooling**, not spatial global-max pooling.
    Repeated cumulative flags are never counted as new spikes. One Conv3 channel
    contains 225 spatial neurons; 400 channels are not 400 individual spatial neurons.
    The 30 bins are ordered SNN bins. Mapping them onto 50–1050 ms is a **model assumption**,
    not a measured experimental stimulus duration.
    """)
    md(r"""
    ## 1 · Conv1–3 weights / وزن‌های لایه‌ها
    Conv1 has shape `4 × 2 × 5 × 5`; Conv2 `400 × 4 × 16 × 16`;
    Conv3 `400 × 400 × 5 × 5` (output × input × height × width).
    Higher-layer kernels act on feature maps, not directly on image pixels.
    **Mean-over-input montages are explicitly summaries**; the exact-slice viewer below
    shows actual learned kernels without averaging. All output channels remain available.
    """)
    code(r"""
    for task in TASKS:
        a=ARR[task]
        fig, axes=plt.subplots(1,3,figsize=(14,3.3))
        for layer,ax in enumerate(axes,1):
            w=a[f'conv{layer}']
            ax.hist(w.ravel(),bins=50,color=COLORS[layer-1],density=True)
            ax.set(title=f'Conv{layer}: {w.shape}',xlabel='Learned synaptic weight',ylabel='Density')
        fig.suptitle(task+' | exact weight distributions',weight='bold')
        fig.tight_layout(); finish(fig,task+'_weight_distributions')
        for layer in (1,2,3):
            w=a[f'conv{layer}']
            if layer==1:
                kernels=[(f'out {o}, input {i}',w[o,i]) for o in range(4) for i in range(2)]
                cols=4
                caption='All exact Conv1 kernels; both input channels'
            else:
                ids=np.unique(np.linspace(0,len(w)-1,24,dtype=int))
                kernels=[(f'out {i}: mean of {w.shape[1]} inputs',w[i].mean(axis=0)) for i in ids]
                cols=6
                caption='24 evenly spaced output channels; input-channel mean, not a pixel filter'
            rows=int(np.ceil(len(kernels)/cols))
            fig,axes=plt.subplots(rows,cols,figsize=(13,rows*1.9),squeeze=False)
            for ax in axes.ravel(): ax.axis('off')
            for ax,(label,kernel) in zip(axes.ravel(),kernels):
                im=ax.imshow(kernel,cmap='viridis',vmin=0,vmax=1,interpolation='nearest')
                ax.set_title(label,fontsize=8)
            fig.suptitle(f'{task} | Conv{layer}\n{caption}',weight='bold')
            fig.subplots_adjust(top=.82 if rows==2 else .88,right=.92,hspace=.45)
            fig.colorbar(im,ax=axes.ravel().tolist(),shrink=.75,label='Weight [0,1]')
            finish(fig,f'{task}_Conv{layer}_weights')

    def inspect_kernel(task='3class',layer=3,output_channel=0,input_channel=0):
        w=ARR[task][f'conv{layer}']
        assert 0 <= output_channel < w.shape[0] and 0 <= input_channel < w.shape[1]
        fig,axs=plt.subplots(1,2,figsize=(9,3.3))
        for ax,k,title in zip(axs,[w[output_channel,input_channel],w[output_channel].mean(axis=0)],
                ['Exact selected input→output kernel','Mean across all input channels (summary)']):
            im=ax.imshow(k,cmap='viridis',vmin=0,vmax=1); ax.set_title(title);fig.colorbar(im,ax=ax)
        fig.suptitle(f'{task}: Conv{layer}, output {output_channel}, input {input_channel}')
        fig.tight_layout();finish(fig,f'{task}_conv{layer}_exact_o{output_channel}_i{input_channel}')
    inspect_kernel('3class',3,0,0)
    inspect_kernel('4class',3,0,0)
    """)
    md(r"""
    ## 2 · Conv3 feature-space PCA: images **and** channels
    **Image PCA:** one point = one image, features = each channel's total first-event
    count over 30 bins and 225 spatial neurons. A standard scaler and PCA are fitted
    **only on clean visual TRAIN**. Original noisy TEST is then projected without refitting.
    Standardization here is a visualization step, never an alteration of the Wang input.

    **Channel PCA:** one point = one Conv3 channel, described by its responses across
    all clean TRAIN images. Point color is its preferred TRAIN class, with ties/zero in gray.
    This is a descriptive preference, not the learned RFF→class connection or a claim that
    every spatial neuron in that channel is selective. PCA does not prove behavioral fit.
    """)
    code(r"""
    PCA_RESULTS={}
    for task in TASKS:
        rows=SAMPLES[task];a=ARR[task];s=META['tasks'][task]
        x=a['channel_events'].sum(axis=1,dtype=np.float64)
        labels=np.array([r['label'] for r in rows]);noise=np.array([r['noise_level'] for r in rows])
        train=np.array([r['split']=='train_augmented' for r in rows])
        noisy=np.array([r['split']=='test_noisy' for r in rows])
        clean=np.array([r['split']=='test_clean' for r in rows])
        scaler=StandardScaler().fit(x[train])
        pca=PCA(n_components=3,svd_solver='full').fit(scaler.transform(x[train]))
        scores=pca.transform(scaler.transform(x))
        np.savez_compressed(OUT/(task+'_PCA_coordinates.npz'),image_scores=scores,labels=labels,
                           noise=noise,train=train,components=pca.components_,mean=scaler.mean_,scale=scaler.scale_)
        fig=plt.figure(figsize=(14,5))
        ax=fig.add_subplot(121);ax3=fig.add_subplot(122,projection='3d')
        for c,name in enumerate(s['classes']):
            ids=noisy&(labels==c)
            ax.scatter(scores[ids,0],scores[ids,1],s=13,alpha=.6,color=COLORS[c],label=name)
            ax3.scatter(*scores[ids].T,s=10,alpha=.6,color=COLORS[c],label=name)
            mu=scores[train&(labels==c)].mean(axis=0)
            ax.scatter(*mu[:2],marker='X',s=150,c=COLORS[c],edgecolors='black')
        ax.set(xlabel='PC1',ylabel='PC2',title='Noisy TEST; X = clean TRAIN class centroid')
        ax.legend();ax.grid(alpha=.15)
        ax3.set(xlabel='PC1',ylabel='PC2',zlabel='PC3',title='Same held image features in 3D')
        ax3.set_box_aspect(None,zoom=.85)
        explained=100*pca.explained_variance_ratio_
        fig.suptitle(f'{task}: image PCA | variance PC1/2/3 = '+', '.join(f'{v:.1f}%' for v in explained),weight='bold')
        fig.tight_layout();finish(fig,task+'_image_PCA_2D_3D')
        # Channels are observations; their response profiles across TRAIN images are features.
        cpca=PCA(n_components=3,svd_solver='full')
        channel_scores=cpca.fit_transform(x[train].T)
        class_means=np.stack([x[train&(labels==c)].mean(axis=0) for c in range(len(s['classes']))])
        preference=np.argmax(class_means,axis=0)
        ties=(class_means==class_means.max(axis=0,keepdims=True)).sum(axis=0)>1
        preference[ties|(class_means.max(axis=0)==0)]=-1
        fig=plt.figure(figsize=(14,5));ax=fig.add_subplot(121);ax3=fig.add_subplot(122,projection='3d')
        for c in [-1]+list(range(len(s['classes']))):
            ids=preference==c;color='#9299a2' if c<0 else COLORS[c]
            name='tied / silent' if c<0 else s['classes'][c]
            ax.scatter(*channel_scores[ids,:2].T,s=20,alpha=.75,c=color,label=f'{name} (n={ids.sum()})')
            ax3.scatter(*channel_scores[ids].T,s=15,alpha=.75,c=color)
        ax.legend(fontsize=8);ax.set(xlabel='Channel PC1',ylabel='Channel PC2')
        ax3.set(xlabel='PC1',ylabel='PC2',zlabel='PC3')
        ax3.set_box_aspect(None,zoom=.85)
        fig.suptitle(task+' | PCA of all 400 channel response profiles (clean visual TRAIN)',weight='bold')
        fig.tight_layout();finish(fig,task+'_channel_PCA_2D_3D')
        PCA_RESULTS[task]=dict(image=scores,channel=channel_scores,labels=labels,noise=noise,
                              noisy=noisy,preference=preference)
    """)
    md("""
    ### Interactive 3D: rotate, zoom and inspect image identities
    The static figures above always work. The HTML copies below are also saved for download.
    """)
    code(r"""
    try:
        import plotly.graph_objects as go
        import plotly.io as pio
        pio.renderers.default='notebook_connected'
        for task in TASKS:
            p=PCA_RESULTS[task];ids=np.flatnonzero(p['noisy']);s=META['tasks'][task]
            fig=go.Figure()
            for c,name in enumerate(s['classes']):
                group=ids[p['labels'][ids]==c]
                fig.add_trace(go.Scatter3d(x=p['image'][group,0],y=p['image'][group,1],z=p['image'][group,2],
                    mode='markers',name=name,marker=dict(size=3,color=COLORS[c],opacity=.7),
                    text=[SAMPLES[task][i]['source_id']+f" | {p['noise'][i]:.0%} noise" for i in group],
                    hovertemplate='%{text}<br>PC1=%{x:.3f}<br>PC2=%{y:.3f}<br>PC3=%{z:.3f}<extra>%{fullData.name}</extra>'))
            fig.update_layout(title=task+' | interactive image PCA, clean-TRAIN-fitted axes',
                              scene=dict(xaxis_title='PC1',yaxis_title='PC2',zaxis_title='PC3'))
            fig.write_html(OUT/(task+'_image_PCA_interactive.html'),include_plotlyjs=True)
            fig.show()
            fig=go.Figure()
            for c in [-1]+list(range(len(s['classes']))):
                group=np.flatnonzero(p['preference']==c)
                fig.add_trace(go.Scatter3d(x=p['channel'][group,0],y=p['channel'][group,1],z=p['channel'][group,2],
                    mode='markers',name='tied/silent' if c<0 else s['classes'][c],
                    marker=dict(size=4,color='#9299a2' if c<0 else COLORS[c],opacity=.8),
                    text=[f'Conv3 channel {i}' for i in group],hovertemplate='%{text}<extra>%{fullData.name}</extra>'))
            fig.update_layout(title=task+' | all 400 Conv3 channel response profiles',
                              scene=dict(xaxis_title='PC1',yaxis_title='PC2',zaxis_title='PC3'))
            fig.write_html(OUT/(task+'_channel_PCA_interactive.html'),include_plotlyjs=True)
            fig.show()
    except ImportError:
        print('Plotly is optional. Static 2D/3D figures are available above.')
    """)
    md(r"""
    ## 3 · Connection map before Wang / نقشهٔ اتصال
    **Actual learned matrix:** 256 RFF features × K classes. These weights are shared
    across images and temporal bins. They are **not direct Conv3 kernel weights** and
    are not a one-to-one anatomical channel→Wang map.
    RFF mixes 3600 regional features nonlinearly, so multiplying/averaging W cannot
    produce an honest linear Conv3→class weight map. The region interventions later
    show its image-dependent functional influence instead.
    """)
    code(r"""
    for task in TASKS:
        w=ARR[task]['connector_weights'];s=META['tasks'][task]
        fig,axs=plt.subplots(1,2,figsize=(11,7),gridspec_kw={'width_ratios':[1,1.4]})
        limit=max(abs(w).max(),1e-12)
        im=axs[0].imshow(w,aspect='auto',cmap='RdBu_r',vmin=-limit,vmax=limit)
        axs[0].set_xticks(range(len(s['classes'])),s['classes'])
        axs[0].set(ylabel='Fixed RFF feature index (0–255)',title='All actual learned output weights')
        fig.colorbar(im,ax=axs[0],label='Signed connection weight')
        top=np.argsort(np.linalg.norm(w,axis=1))[-20:][::-1]
        im=axs[1].imshow(w[top],aspect='auto',cmap='RdBu_r',vmin=-limit,vmax=limit)
        axs[1].set_xticks(range(len(s['classes'])),s['classes'])
        axs[1].set_yticks(range(len(top)),top)
        axs[1].set(ylabel='RFF index',title='20 strongest rows by weight-vector norm')
        fig.suptitle(task+' | '+s['connection_supervision'],weight='bold')
        fig.tight_layout();finish(fig,task+'_actual_connection_map')
    """)
    md(r"""
    ## 4 · Image → raw evidence → fixed normalization → actual Wang dynamics
    Let `e(t,k) = max(0, φ(t) W_k)`. The actual sensory input is:

    \[
    e_c(t,k)=c\,e(t,k)+(1-c)\,\mathrm{mean}_{j}e(t,j),\qquad
    u(t,k)=e_c(t,k)/q_{95,\mathrm{clean\ visual\ TRAIN}},\qquad
    \lambda(t,k)=40\,g\,u(t,k)\ \mathrm{Hz}.
    \]

    **Rows:** exact original image; unscaled rectified evidence; fixed-TRAIN-normalized
    evidence; actual scaled Poisson rate; actual saved causal Wang population rate.
    “Normalized” does **not** mean division by an individual image's maximum or sum.
    No probabilities or fabricated electrical currents enter these plots.

    Each column is one original noise variant of the same source. Common y-scales across
    noise within a source preserve differences in input strength. The 20 Hz line alone
    is not the entire decision rule: locked dwell and gate requirements still apply.
    A saved neural decision time is not human decisionTimes or reactionTimes.
    """)
    code(r"""
    def plot_source(task,label):
        s=META['tasks'][task];a=ARR[task];classes=s['classes']
        examples=sorted([x for x in s['examples'] if x['label']==label],key=lambda x:x['noise'])
        assert len(examples)==5
        bounds=a['boundaries_ms'];clock=np.arange(3000.)
        scales=[]
        for field in ('raw_evidence','contrasted_evidence','rate_Hz','Wang_Hz'):
            mx=max(float(a[f"example_{e['index']}_{field}"].max()) for e in examples)
            if field=='contrasted_evidence':mx/=s['static_q95']
            scales.append(max(mx*1.08,1e-9))
        fig,axs=plt.subplots(5,5,figsize=(19,15),gridspec_kw={'height_ratios':[1.1,1,1,1,1.35]})
        for col,e in enumerate(examples):
            key=f"example_{e['index']}";ep=e['endpoint']
            axs[0,col].imshow(Image.open(DATA/e['image']));axs[0,col].axis('off')
            axs[0,col].set_title(f"{e['noise']:.0%} gray-pixel noise",weight='bold')
            arrays=[a[key+'_raw_evidence'],a[key+'_contrasted_evidence']/s['static_q95'],a[key+'_rate_Hz']]
            for r,values in enumerate(arrays,1):
                ax=axs[r,col]
                for k,name in enumerate(classes):ax.stairs(values[:,k],bounds,color=COLORS[k],lw=1.3,label=name)
                ax.set(xlim=(0,1200),ylim=(0,scales[r-1]),xlabel='Model time (ms)')
                ax.axvspan(50,1050,color='#deebed',alpha=.4);ax.grid(alpha=.16)
            ax=axs[4,col]
            for k,name in enumerate(classes):ax.plot(clock,a[key+'_Wang_Hz'][k],color=COLORS[k],lw=1.1)
            ax.axhline(20,color='#66717b',ls=':');ax.axvspan(50,1050,color='#deebed',alpha=.4)
            if ep['L_s'] is not None:
                ax.axvline(50+1000*ep['L_s'],color='#263342',ls='--',lw=1)
            choice=classes[ep['choice']] if ep['choice']>=0 else ('tie' if ep['tie'] else 'no decision')
            ax.set(title='Actual choice: '+choice,xlim=(0,3000),ylim=(0,max(scales[-1],25)),xlabel='Simulation time (ms)')
            ax.grid(alpha=.16)
        for r,label_text in enumerate(['Original TEST image','Raw rectified evidence\n(dimensionless)',
                'Contrast + fixed TRAIN q95\n(dimensionless)','Actual sensory rate\n(Hz per neuron)',
                'Actual Wang causal rate\n(Hz per neuron)']):
            axs[r,0].set_ylabel(label_text)
        axs[1,0].legend(ncol=len(classes),fontsize=8,loc='upper left')
        fig.suptitle(f"{task} | {classes[label]} | {examples[0]['source_id']}\n"
            f"gain {s['gain']:g}, contrast {s['contrast']:g}, fixed q95 {s['static_q95']:.6g}; one saved repeat/image",
            weight='bold',fontsize=16)
        fig.tight_layout(rect=(0,0,.995,.95));finish(fig,task+'_'+classes[label]+'_complete_input_decision')

    for task in TASKS:
        for label in range(len(META['tasks'][task]['classes'])):plot_source(task,label)
    """)
    md(r"""
    ## 5 · Informative feature regions on real TEST images (not Grad-CAM)
    A standard Grad-CAM requires gradients through the selected model output.
    Hard first-spike thresholding and the saved stochastic Wang simulation do not
    supply those gradients in this inference path. No surrogate gradient is invented here.

    Instead, for each image and each Conv3 region we remove its cached first events,
    replay the **same frozen connector**, and measure the change in integrated class
    input (Hz·s). For the displayed true-class margin:

    `effect = original [class − strongest competitor] − ablated [class − strongest competitor]`.

    Red supports the class margin; blue opposes it. The coarse 3×3 heatmap is overlaid
    on the image only as a **schematic Conv3-grid projection**. Pooling, padding and
    overlapping receptive fields mean this is not precise pixel localization. It
    explains evidence formation; Wang was not rerun after deletion.
    """)
    code(r"""
    def region_margin_effect(task,e):
        a=ARR[task];key=f"example_{e['index']}";label=e['label']
        base=(a[key+'_rate_Hz']*np.diff(a['boundaries_ms'])[:,None]/1000).sum(axis=0)
        changes=a[key+'_region_effect_Hzs']
        removed=base[None,None,:]-changes
        other=[i for i in range(len(base)) if i!=label]
        return (base[label]-base[other].max())-(removed[:,:,label]-removed[:,:,other].max(axis=-1))

    for task in TASKS:
        s=META['tasks'][task];a=ARR[task]
        chosen=[e for e in s['examples'] if np.isclose(e['noise'],.68) or np.isclose(e['noise'],.92)]
        effect={e['index']:region_margin_effect(task,e) for e in chosen}
        limit=max(max(abs(v).max() for v in effect.values()),1e-12)
        fig,axs=plt.subplots(len(s['classes']),4,figsize=(13,3.3*len(s['classes'])),squeeze=False)
        for label,cls in enumerate(s['classes']):
            for j,noise in enumerate((.68,.92)):
                e=next(x for x in chosen if x['label']==label and np.isclose(x['noise'],noise))
                im=np.asarray(Image.open(DATA/e['image']).convert('RGB'))
                heat=effect[e['index']];ax=axs[label,2*j]
                ax.imshow(im);ax.axis('off');ax.set_title(f'{cls} · {noise:.0%}\nOriginal TEST image',fontsize=9)
                ax=axs[label,2*j+1];ax.imshow(im)
                overlay=ax.imshow(heat,extent=(-.5,im.shape[1]-.5,im.shape[0]-.5,-.5),
                                  cmap='RdBu_r',vmin=-limit,vmax=limit,alpha=.55,interpolation='nearest')
                ax.axis('off');ax.set_title('Conv3 region influence\nSchematic overlay',fontsize=9)
        fig.suptitle(task+' | frozen connector region deletion, schematic overlay (not Grad-CAM)',weight='bold')
        fig.subplots_adjust(top=.9,bottom=.08,wspace=.06,hspace=.23,right=.89)
        fig.colorbar(overlay,ax=axs.ravel().tolist(),shrink=.65,label='Change in class-vs-competitor input margin (Hz·s)')
        finish(fig,task+'_feature_region_overlays')
    """)
    md(r"""
    ## 6 · Spike timing, activity and input balance
    These plots help distinguish sparse/silent representations, weak class contrast,
    and decision amplification. “Events/bin” is a count, **not Hz**. Global first-event
    counts sum at most 225 per channel over the complete sequence.
    """)
    code(r"""
    for task in TASKS:
        s=META['tasks'][task];a=ARR[task]
        fig,axs=plt.subplots(2,2,figsize=(14,8))
        e=next(x for x in s['examples'] if x['label']==0 and np.isclose(x['noise'],.92))
        x=a[f"example_{e['index']}_regional_events"].sum(axis=(-1,-2))
        im=axs[0,0].imshow(x.T,aspect='auto',origin='lower',extent=(.5,30.5,-.5,399.5),cmap='magma')
        axs[0,0].set(title=f"{s['classes'][0]}, 92% noise: all 400 channels",xlabel='Ordered SNN bin',ylabel='Conv3 channel')
        fig.colorbar(im,ax=axs[0,0],label='First events / channel / bin')
        for c,name in enumerate(s['classes']):
            totals=[];power=[];gaps=[]
            for noise in (.68,.74,.80,.86,.92):
                ep=next(z for z in s['examples'] if z['label']==c and np.isclose(z['noise'],noise))
                key=f"example_{ep['index']}"
                totals.append(a[key+'_regional_events'].sum())
                hz=a[key+'_rate_Hz'];mean=(hz*np.diff(a['boundaries_ms'])[:,None]).sum(axis=0)/1000
                power.append(mean.sum());gaps.append(np.sort(mean)[-1]-np.sort(mean)[-2])
            for ax,y in zip([axs[0,1],axs[1,0],axs[1,1]],[totals,power,gaps]):
                ax.plot([68,74,80,86,92],y,'o-',c=COLORS[c],label=name)
        axs[0,1].set(title='Total Conv3 first events',ylabel='Event count')
        axs[1,0].set(title='Total time-mean sensory input across classes',ylabel='Sum of class input rates (Hz)')
        axs[1,1].set(title='Top two mean input rates: separation',ylabel='Input rate gap (Hz)')
        for ax in [axs[0,1],axs[1,0],axs[1,1]]:
            ax.set_xlabel('Gray-pixel noise (%)');ax.set_xticks([68,74,80,86,92]);ax.grid(alpha=.2);ax.legend()
        fig.suptitle(task+' | same outcome-independent source per class; descriptive examples',weight='bold')
        fig.tight_layout();finish(fig,task+'_activity_and_input_balance')
    """)
    md(r"""
    ## 7 · Conv3 channel combinations across noise / فعالیت و برتری ترکیب‌های Conv3
    Each line follows one true image class and its 16 channels selected on visual
    TRAIN. Solid lines are TEST views; dashed lines are in-sample TRAIN. Each TEST
    point averages 36 views per class; each TRAIN point averages 374. The TEST
    views are different views of objects represented in TRAIN.

    - **Activity** counts first-spike events over all 30 bins, averaged per selected channel.
    - **Raw advantage** subtracts the highest activity among the other class groups
      for each image, then averages. Shared channels are counted in every group they belong to.
    - **Weighted advantage** uses the same comparison with the frozen signed decoder
      scores, including all 3 × 3 regions and both time windows. Zero is a tie; a
      negative value favors the rival. These scores have no physical units.

    This diagnostic uses visual category labels and cached Conv3 activity.
    It does not simulate Wang or fit human choices.
    """)
    summary_path = Path(__file__).resolve().parents[1] / 'notebooks' / 'conv3_noise_activity.json'
    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    code('conv3_noise_activity = ' + repr(summary) + '\n\n' + textwrap.dedent(r"""
    from matplotlib.lines import Line2D

    def plot_conv3_channel_combinations(summary):
        metrics = (
            ('activity', 'Selected-channel activity', 'First events per channel'),
            ('raw_margin', 'Raw activity advantage', 'Events per channel vs. strongest rival'),
            ('score_margin', 'Weighted score advantage', 'Score vs. strongest rival'),
        )
        levels = summary['noise_levels']
        x = np.arange(len(levels))
        fig, axes = plt.subplots(2, 3, figsize=(14.2, 8), sharex=True)
        colors = {'Car': '#3569a7', 'Cow': '#b05a15', 'Dog': '#7650a1',
                  'Horse': '#31713e', 'Cup': '#087984', 'Pear': '#a83462'}
        for row, task in enumerate(('3class', '4class')):
            record = summary['tasks'][task]
            assert record['checkpoint_sha256'] == META['tasks'][task]['checkpoint_sha256']
            classes = record['classes']
            for column, (field, title, units) in enumerate(metrics):
                ax = axes[row, column]
                for label in classes:
                    color = colors[label.title()]
                    for split in ('train', 'test'):
                        y = record['values'][split][label][field]
                        ax.plot(x, y, color=color, lw=2.2 if split == 'test' else 1.35,
                                ls='-' if split == 'test' else '--',
                                alpha=1 if split == 'test' else .6,
                                marker='o' if split == 'test' else None, ms=4)
                if field != 'activity':
                    ax.axhline(0, color='#606a75', lw=.85, zorder=0)
                ax.set(ylabel=units, xlim=(-.25, len(levels)-.75))
                ax.grid(axis='y', alpha=.23)
                if row == 0:
                    ax.set_title(title, fontweight='semibold', pad=10)
                else:
                    ax.set_xticks(x, [str(level) for level in levels])
                    ax.set_xlabel('Gray-pixel noise level (%)')
            axes[row, 0].text(-.22, .5, f'{len(classes)} classes', transform=axes[row, 0].transAxes,
                              ha='center', va='center', rotation=90, fontweight='bold')
        class_handles = [Line2D([0], [0], color=color, lw=2, marker='o', ms=4, label=label)
                         for label, color in colors.items()]
        split_handles = [Line2D([0], [0], color='#303744', lw=2, label='Test'),
                         Line2D([0], [0], color='#303744', lw=1.4, ls='--', label='Train')]
        fig.suptitle('Activity and class separation in selected Conv3 channels',
                     x=.50, y=.973, fontsize=17, fontweight='bold')
        fig.legend(handles=class_handles + split_handles, loc='upper center',
                   bbox_to_anchor=(.5, .925), ncol=8, frameon=False)
        fig.subplots_adjust(left=.10, right=.98, bottom=.10, top=.83, wspace=.32, hspace=.25)
        finish(fig, 'conv3_channel_activity_by_noise')

    plot_conv3_channel_combinations(conv3_noise_activity)
    """).strip())
    md(r"""
    ## 8 · Inspect one image in more detail
    Edit `task`, `index`, `output_channel`, `input_channel` and rerun the relevant cell.
    Indices below refer to the exported original TEST rows. The signed input gap here
    is descriptive and is not calibrated human confidence.
    """)
    code(r"""
    for task in TASKS:
        print(task,[(e['index'],META['tasks'][task]['classes'][e['label']],int(e['noise']*100))
                    for e in META['tasks'][task]['examples']])

    def inspect_image(task='3class',index=None):
        s=META['tasks'][task];a=ARR[task]
        e=next(z for z in s['examples'] if index is None or z['index']==index)
        key=f"example_{e['index']}";classes=s['classes']
        fig,axs=plt.subplots(2,2,figsize=(13,8))
        axs[0,0].imshow(Image.open(DATA/e['image']));axs[0,0].axis('off')
        axs[0,0].set_title(f"{e['source_id']} | {e['noise']:.0%}")
        x=a[key+'_regional_events']
        im=axs[0,1].imshow(x.sum(axis=(0,1))/(400*25)*100,cmap='viridis',vmin=0,vmax=100)
        axs[0,1].set_title('Conv3 first-spike occupancy by region')
        fig.colorbar(im,ax=axs[0,1],label='Spatial neurons fired (%)')
        hz=a[key+'_Wang_Hz'];time=np.arange(hz.shape[1])
        for k,name in enumerate(classes):axs[1,0].plot(time,hz[k],c=COLORS[k],label=name)
        ordered=np.sort(hz,axis=0)
        axs[1,1].plot(time,ordered[-1]-ordered[-2],c='#008c94')
        axs[1,1].set(title='Instantaneous winner−runner-up rate gap',xlabel='Simulation time (ms)',ylabel='Gap (Hz)')
        axs[1,0].set(title='Actual causal population dynamics',xlabel='Simulation time (ms)',ylabel='Rate (Hz)')
        axs[1,0].axhline(20,ls=':',c='#66717b');axs[1,0].legend()
        if e['endpoint']['L_s'] is not None:
            for ax in axs[1]:ax.axvline(50+1000*e['endpoint']['L_s'],ls='--',c='#263342')
        for ax in axs[1]:ax.axvspan(50,1050,color='#deebed',alpha=.4);ax.grid(alpha=.2)
        fig.tight_layout();finish(fig,f'{task}_image_{e["index"]}_inspection')
        print('Saved actual endpoint:',json.dumps(e['endpoint'],indent=2))
        print('Physical native execution:',e['physical_native_path'])
    inspect_image('3class')
    inspect_image('4class')

    # Optional live widget (static complete source panels above do not depend on widgets):
    # import ipywidgets as widgets
    # widgets.interact(inspect_image, task=widgets.Dropdown(options=TASKS), index=widgets.fixed(None))
    # inspect_kernel('4class', layer=3, output_channel=100, input_channel=25)
    """)
    md(r"""
    ## What these figures can and cannot establish
    - PCA shows representation geometry, not validated human fit or proof of absent information.
    - Region deletion measures the fixed connector's dependence on cached Conv3 regions.
      It is not pixel Grad-CAM and does not measure a re-simulated causal decision effect.
    - Input is sensory Poisson rate per neuron (Hz); electrical currents (nA) were not
      recorded in this capsule. Background drive remains part of the saved circuit.
    - Displayed 1 ms population samples came from native 0.1 ms simulation and 50 ms causal rates.
    - One actual repeat per example does not estimate a per-image choice probability.
    - K3 and K4 have distinct checkpoints, connector supervision and training histories.
      Differences do not isolate the effect of the number of alternatives.

    The complete capsule, image hashes, connection matrices, PCA coordinates and every
    generated PNG/SVG/interactive HTML can be downloaded from this notebook's outputs.
    """)
    code(r"""
    report=dict(status='visualization_completed',schema=META['schema'],
        figures=SAVED,input_inventory_sha256=digest(DATA/'inventory.json'),
        new_fits=0,new_neural_paths=0,raw_subject_records=False,grad_CAM=False,
        attribution='Conv3 regional first-event deletion; schematic overlay only',
        actual_native_trajectories=35,human_fit_accepted=False)
    (OUT/'visualization_report.json').write_text(json.dumps(report,indent=2))
    print('Completed',len(SAVED),'figures. Saved to',OUT)
    print('This notebook changed neither the fitted models nor the recorded neural outputs.')
    """)
    for i,cell in enumerate(result):cell['id']=f'explorer-{i:03d}'
    return result
