"""Plot every retained Week 15 model as viridis speed maps from saved predictions (no retraining)."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
from plot_step_transolver import load_fields
from plot_family_transolver import filtered_reverse
from train_week15_vanilla_deeponet import case_metrics,sha256
ROOT=Path(__file__).resolve().parents[1]

def draw(path,title,ref,models,filtered=False):
    """Speed maps with streamlines; the title is not drawn (house style) and the
    per-model metrics go to all_models_figure_provenance.json for captions."""
    shape=tuple(ref['shape']);mask=ref['mask'].astype(bool).reshape(shape)
    xy=ref['coordinates'].reshape(*shape,2);x,y=xy[0,:,0],xy[:,0,1]
    records=[('CFD',ref['truth'])]+models
    rows=len(records)//2+1  # the cell after the last panel holds the colour bar
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12})
    fig=plt.figure(figsize=(12.4,rows*1.62+.25),facecolor='white',layout='constrained')
    fig.get_layout_engine().set(w_pad=.05,h_pad=.05,wspace=.03,hspace=.02)
    grid=fig.add_gridspec(rows,2)
    values=[np.hypot(a[:,0],a[:,1]) for _,a in records]
    vmax=max(float(v[mask.ravel()].max()) for v in values)
    cm=plt.get_cmap('viridis').copy();cm.set_bad('#8c8c8c');norm=Normalize(0,vmax)
    metrics=[]
    for k,((name,arr),v) in enumerate(zip(records,values)):
        row,col=divmod(k,2)
        ax=fig.add_subplot(grid[row,col]);ax.set_facecolor('#8c8c8c')  # masked solid cells show the grey background
        a=arr.reshape(*shape,3)
        im=ax.pcolormesh(x,y,np.ma.masked_where(~mask,v.reshape(shape)),shading='gouraud',cmap=cm,norm=norm,rasterized=True)
        ax.streamplot(np.linspace(x[0],x[-1],len(x)),np.linspace(y[0],y[-1],len(y)),np.ma.masked_where(~mask,a[:,:,0]),np.ma.masked_where(~mask,a[:,:,1]),color='white',density=.8,linewidth=.5,arrowsize=.55)
        ax.set(xlim=(0,5),ylim=(0,1),aspect='equal')
        ax.set_yticks([0,.5,1]);ax.set_yticklabels(['0','0.5','1'])
        ax.tick_params(labelsize=11,length=3,pad=2)
        if k+2<len(records):
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel('x / H',fontsize=12,labelpad=1)
        if col==0:ax.set_ylabel('y / H',fontsize=12,labelpad=1)
        else:ax.tick_params(labelleft=False)
        ax.set_title(f'({chr(97+k)}) {name}',loc='left',fontsize=12.5,pad=4)
        if k:
            m=case_metrics(ref['truth'],arr,mask.ravel())
            if filtered:
                a1,a2=[filtered_reverse(a,mask.ravel(),shape) for a in (ref['truth'],arr)]
                iou=np.count_nonzero(a1&a2)/max(1,np.count_nonzero(a1|a2))
            else:iou=m['reverse_iou']
            metrics.append(dict(model=name,velocity_percent=float(m['velocity_percent']),reverse_iou=float(iou)))
    host=fig.add_subplot(grid[rows-1,1] if len(records)%2 else grid[rows-1,:]);host.axis('off')
    cax=host.inset_axes([.12,.55,.76,.16])
    cb=fig.colorbar(ScalarMappable(norm=norm,cmap=cm),cax=cax,orientation='horizontal')
    cb.locator=MaxNLocator(nbins=5,steps=[1,2,2.5,5,10]);cb.formatter=FormatStrFormatter('%g');cb.update_ticks()
    cb.ax.tick_params(labelsize=11,length=3,pad=2);cb.set_label('Speed (stored units); grey = solid',fontsize=12,labelpad=3)
    fig.savefig(path,dpi=200,metadata={'Description':title});plt.close(fig)
    return metrics

def main():
    fields=load_fields(100);ref=fields['geom']
    models=[(n,fields[k]['prediction']) for n,k in [('Geo-DeepONet','geom'),('FNO','fno'),('U-FNO','ufno'),('Original Transolver','transolver_17')]]
    p=ROOT/'results/step_transolver/all_models_g011_Re100.png'
    m1=draw(p,'Week 15 | central-obstacle channel g011 | Re = 100',ref,models)
    refs=ROOT/'results/family_transolver/reference'
    labels=[('Historical ordinary DeepONet','deeponet_seed17'),('Historical Geom-DeepONet','geom_seed17'),('Historical Geo-FNO','geofno_seed17'),('LR-tuned Geom-DeepONet','geom_author_fresh_lr1e-3_seed17_best_predictions'),('LR-tuned SMART','smart_author_lr1e-3_seed17_best_predictions'),('LR-tuned DoMINO','domino_author_lr1e-3_seed17_best_predictions'),('Matched GeoTransolver','geotransolver_author_seed17'),('PhysicsX-inspired proxy','px_context_proxy_seed17'),('LIFT wall-feature proxy','lift_wall_proxy_seed17')]
    paths=[refs/(key+'_g049_Re100.npz') for _,key in labels]
    paths.append(ROOT/'results/family_transolver/seed_17/g049_Re100_medium_prediction.npz')
    with np.load(paths[-1]) as z:ref={k:z[k].copy() for k in z.files}
    models=[];fluid=ref['mask'].astype(bool)
    for (name,_),path in zip(labels+[('Original Transolver','')],paths):
        with np.load(path) as z:
            np.testing.assert_array_equal(z['mask'].ravel(),ref['mask'].ravel())
            t=z['truth'].reshape(-1,3);t0=ref['truth']
            np.testing.assert_allclose(t[:,:2],t0[:,:2],rtol=1e-6,atol=1e-6)
            np.testing.assert_allclose(t[fluid,2]-t[fluid,2].mean(),t0[fluid,2]-t0[fluid,2].mean(),rtol=1e-5,atol=1e-6)
            models.append((name,z['prediction'].reshape(-1,3).copy()))
    m2=draw(ROOT/'results/family_transolver/all_models_g049_Re100.png','Week 15 | double-step g049 | Re = 100 | all retained models',ref,models,True)
    provenance={'builder_sha256':sha256(Path(__file__)),'family_inputs':{str(p.relative_to(ROOT)):sha256(p) for p in paths},'central_obstacle_metrics':m1,'double_step_metrics':m2,'colormap':'viridis, continuous Gouraud-shaded speed; common full-range scale per figure; grey = solid','display':'No figure title or in-panel metrics; panel labels are model names; metrics are listed here for captions; each model has its own streamlines; seed 17; training protocols differ','figure_titles_not_drawn':{'all_models_g011_Re100.png':'Week 15 | central-obstacle channel g011 | Re = 100','all_models_g049_Re100.png':'Week 15 | double-step g049 | Re = 100 | all retained models'},'original_archived_figures':'retained unchanged in results/week15_postaudit','no_retraining':True}
    (ROOT/'results/family_transolver/all_models_figure_provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
if __name__=='__main__':main()
