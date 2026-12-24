from predict import *

def cluster_draws(g,c):
    # Resample whole identities within categories, fixing all out-of-fold predictions.
    rng=np.random.default_rng(718)
    objects,ix=np.unique(g,return_inverse=True)
    weights=np.zeros((4000,len(objects)))
    for category in np.unique(c//5):
        ids=np.unique(ix[c//5==category])
        weights[:,ids]=rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),len(weights))
    return weights,ix
def main():
    results=[]; cells=[]; means=[]
    for k in [3,4]:
        task=f'{k}class'
        cats,c,g,mask,y,alt,pre,ful=data(k)
        encoded=np.load(L/f'{task}_latencies.npz')['inputs'][:,1]
        for ep,endpoint in enumerate(ENDS):
            ok=mask if ep==2 else np.ones(len(y),bool)
            cell=c[ok]; group=g[ok]
            draws,ix=cluster_draws(group,cell)
            settings=[('main',pre,y,.1),('weak',pre,y,.01),('strong',pre,y,1.),
                      ('full_visual',ful,y,.1),('held_condition',pre,y,.1),
                      ('clipped_full',ful,y,.1),('clipped',pre,y,.1),('encoded_control',pre,y,.1)]
            if k==3:settings.append(('drop_conflict',pre,alt,.1))
            for run,features,target,lam in settings:
                loco=run=='held_condition'
                truth=target[ok,ep]
                X=[x[ok] for x in features]
                pred=fit(X,truth,cell,group,lam,'cell' if loco else 'object',
                         control=encoded[ok] if run=='encoded_control' else None,clip=run.startswith('clipped'))
                error=(pred-truth[:,None])**2
                if loco:
                    # Estimate a held-out condition mean from all its individual predictions.
                    error=np.array([(pred[cell==i].mean(0)-truth[cell==i].mean())**2 for i in range(k*5)])
                mse=error.mean(0)
                gain=(mse[2:7]-mse[1])/mse[0]*100
                individual=(mse[0]-mse[7:])/mse[0]*100
                total=100*(1-mse[1]/mse[0])
                intv=np.full((2,6),np.nan)
                if run=='main':
                    by_object=np.zeros((draws.shape[1],12))
                    np.add.at(by_object,ix,error)
                    e=draws@by_object
                    intv=np.quantile(100*(e[:,[0,2,3,4,5,6]]-e[:,1:2])/e[:,0:1],[.025,.975],axis=0)
                for j,b in enumerate(BLOCKS):
                    results.append(dict(task=task,endpoint=endpoint,run=run,block=b,images=len(truth),
                        base_rmse=np.sqrt(mse[0]),full_rmse=np.sqrt(mse[1]),without_rmse=np.sqrt(mse[j+2]),
                        full_gain=total,full_lo=intv[0,0],full_hi=intv[1,0],solo_gain=individual[j],
                        unique_gain=gain[j],lo95=intv[0,j+1],hi95=intv[1,j+1]))
                if run!='main' and not loco:continue
                for i in range(k*5):
                    who=cell==i
                    row=dict(task=task,category=cats[i//5],replacement_pct=LEVELS[i%5],endpoint=endpoint,
                             images=int(who.sum()),objects=len(np.unique(group[who])),human_image_mean=truth[who].mean(),
                             base_prediction=pred[who,0].mean(),full_prediction=pred[who,1].mean())
                    if loco:
                        for j,b in enumerate(BLOCKS):
                            row['abs_error_reduction_'+b]=np.sqrt(error[i,j+2])-np.sqrt(error[i,1])
                        means.append(row)
                        continue
                    v=error[who].mean(0)
                    row.update(base_rmse=np.sqrt(v[0]),full_rmse=np.sqrt(v[1]),full_gain=100*(1-v[1]/v[0]))
                    for j,b in enumerate(BLOCKS):
                        row['gain_'+b]=100*(v[j+2]-v[1])/v[0]
                        row['rmse_reduction_'+b]=np.sqrt(v[j+2])-np.sqrt(v[1])
                    cells.append(row)
        print(task,'finished',flush=True)
    summary=pd.DataFrame(results)
    main=summary[summary.run=='main']
    for name,table in [('summary',main),('sensitivity',summary),('by_condition',pd.DataFrame(cells)),('held_condition',pd.DataFrame(means))]:
        table.to_csv(OUT/(name+'.csv'),index=False,float_format='%.9g')
    print(main.pivot(index=['task','endpoint'],columns='block',values='unique_gain').round(3))
    print(main.drop_duplicates(['task','endpoint'])[['task','endpoint','full_gain','full_lo','full_hi']].round(3))
if __name__=='__main__':main()
