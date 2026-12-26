"""Further diagnostics without imputing missing values or changing the frozen analysis."""
from worm_replay import D,grid,summarise,score,test,rad
import json,numpy as np
cfg=json.loads((D/'protocol.json').read_text())
a=json.loads((D/'results.json').read_text())
rng=np.random.default_rng(54179)
hists=[];hier=[];phys=[];ids={}
for n in test:
    t,dt=grid(n)
    x=(t['x']-cfg['center'])/cfg['scale']
    w=np.lib.stride_tricks.sliding_window_view(x,4)
    u,v=w[:,0],w[:,3]
    known=np.isfinite(u)&np.isfinite(v)
    inside=known&(np.hypot(u,v)<=rad)
    impossible=(abs(u)>rad)|(abs(v)>rad)|(known&~inside)
    # For each scheduled lag pair a recorded endpoint outside the radius excludes entry.
    p=np.isfinite(w[:,:3]).all(1); c=p&np.isfinite(v)
    miss=p&~np.isfinite(v)
    natural=miss&(t['stage'][3:]|t['absent'][3:])
    s=score(w[:,:3],cfg); pos=s>0
    block=np.floor(np.arange(len(w))*dt/30).astype(int)
    masks=[natural,natural&pos,c,c&pos]
    count=np.array([np.bincount(block[m],minlength=block.max()+1) for m in masks]).T
    weights=rng.multinomial(len(count),np.full(len(count),1/len(count)),size=21000)
    ct=weights@count;ct=ct[(ct[:,0]>0)&(ct[:,2]>0)]
    h=ct[:,1]/ct[:,0]-ct[:,3]/ct[:,2];hier.append(rng.choice(h,size=20000))
    sl=s[natural].mean()-inside.sum()/len(w)
    obs=a['trials'][n]
    hist=lambda k:np.array(obs[k]['phase'])/sum(obs[k]['phase'])
    ids[n]=dict(scheduled_starts=len(w),observed_endpoint_pairs=int(known.sum()),
                entry_lower=inside.mean(),entry_upper=1-impossible.mean(),known_entering=int(inside.sum()),
                natural_short_mean=s[natural].mean(),complete_short_mean=s[c].mean(),
                reference_entry=inside[c].mean(),phase_TV=.5*abs(hist('natural')-hist('complete')).sum())
    phys.append([ids[n]['entry_lower'], ids[n]['entry_upper'],s[natural].mean(),inside[c].mean()])
i=rng.integers(0,len(test),size=(20000,len(test)))
delta=np.array(hier)[i,np.arange(len(i))[:,None]].mean(1)
phys=np.array(phys); rows=phys[i].mean(1)
out=dict(per_trial=ids,equal_weight_bounds=phys.mean(0)[:2].tolist(),hier_difference_ci=np.percentile(delta,[2.5,97.5]).tolist(),
         short_mean_minus_complete_entry_ci=np.percentile(rows[:,2]-rows[:,3],[2.5,97.5]).tolist())
(D/'missingness_bounds.json').write_text(json.dumps(out,indent=2))
print(out)

