
from pathlib import Path
import hashlib,json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent/"redesign_teal_plum"
OUT.mkdir(exist_ok=True)
E1=ROOT/"results/20261115T223822Z_riad-summary_fdc319/e1_by_dataset.csv"
B1=ROOT/"results/20261117T101719Z_figures_b6b0f5/fig6_b1_leak.csv"
INK,TEAL,PLUM,GRAY,BAND="#163F3E","#147D78","#9B416F","#788B8A","#E7EDEA"
plt.rcParams.update({"font.family":["Inter","Segoe UI","Arial"],"font.size":16,"text.color":INK,"axes.labelcolor":INK,"xtick.color":INK,"ytick.color":INK,"figure.facecolor":"white","axes.facecolor":"white","savefig.facecolor":"white","savefig.dpi":450,"pdf.fonttype":42})
d=pd.read_csv(E1)
d["label"]=d.category.str.replace("_"," ")+" "+d.res.astype(str)+d.encoder.map({"dinov2":"","ijepa":" · I-JEPA"})
order=list(dict.fromkeys(d.label))[::-1]; y={lab:i for i,lab in enumerate(order)}
fig,axes=plt.subplots(2,1,figsize=(8,8.6),sharex=True)
for ax,stratum,title in zip(axes,["suppression (defective target)","false alarm (defect-free target)"],["Defective target: does it get hidden?","Clean target: does it get flagged?"]):
 s=d[d.stratum==stratum]
 for lab in order:
  n=s[s.label==lab].noise_pct_of_tde.min()
  ax.barh(y[lab],2*n,left=-n,height=.82,color=BAND,zorder=0)
 for model,color,off,marker in [("unrestricted",INK,.17,"o"),("prototype",TEAL,-.17,"D")]:
  m=s[s.model==model]
  ax.errorbar(m.effect_pct_of_tde,[y[l]+off for l in m.label],xerr=[m.effect_pct_of_tde-m.ci_pct_lo,m.ci_pct_hi-m.effect_pct_of_tde],fmt=marker,ms=7,color=color,elinewidth=2,capsize=3,zorder=3)
 ax.axvline(0,color=INK,lw=1.2)
 ax.set_yticks(range(len(order)),order,fontsize=14)
 ax.set_title(title,loc="left",fontsize=18,fontweight="bold",pad=14)
 ax.set_xlim(-10,10); ax.set_xticks([-10,-5,0,5,10])
 for side in ("top","right","left","bottom"): ax.spines[side].set_visible(False)
 ax.tick_params(axis="y",length=0,pad=9); ax.tick_params(axis="x",length=0)
axes[1].set_xlabel("Score change, % of target defect signal",labelpad=10)
handles=[plt.Line2D([],[],marker="o",ls="",color=INK,ms=8,label="Unrestricted"),plt.Line2D([],[],marker="D",ls="",color=TEAL,ms=8,label="Normal-prototype"),plt.Rectangle((0,0),1,1,color=BAND,label="Clean camera-swap noise")]
fig.legend(handles=handles,loc="lower center",ncol=2,frameon=False,fontsize=14,bbox_to_anchor=(.5,.005))
fig.tight_layout(rect=(0,.10,1,1),h_pad=2)
for ext in ("png","pdf"): fig.savefig(OUT/("chart_realiad."+ext))
plt.close(fig)
d=pd.read_csv(B1); d=d[d.endpoint=="SR"].set_index("arm")
fig,ax=plt.subplots(figsize=(8,5.2))
rows=[("L-unrestricted","Unrestricted, with copy path",PLUM,2.6),("Q-unrestricted","Unrestricted, no copy path (control)",GRAY,1.4),("L-prototype","Normal-prototype",TEAL,.2)]
labels=[]
for arm,label,color,yv in rows:
 r=d.loc[arm]; v,lo,hi=100*r.value,100*r.ci_lo,100*r.ci_hi
 ax.text(0,yv+.39,label,fontsize=16,fontweight="bold",va="bottom")
 ax.barh(yv,v,color=color,height=.42,zorder=3)
 ax.errorbar(v,yv,xerr=[[v-lo],[hi-v]],color=INK,elinewidth=1.8,capsize=4,zorder=4)
 value=f"{v:.1f}%" if v>=2 else f"{v:.2f}%"
 labels.append(value)
 ax.text(hi+.5,yv,value,fontsize=20,fontweight="bold",va="center",color=color)
assert labels==["19.1%","5.1%","1.06%"],labels
ax.axvline(10,color=INK,ls=(0,(3,3)),lw=1.4,zorder=1)
ax.text(10.3,3.36,"preset 10% threshold",fontsize=13,va="bottom")
ax.set_xlim(0,24);ax.set_ylim(-.4,3.7);ax.set_yticks([]);ax.set_xticks([0,10,20])
ax.set_xlabel("Defect signal lost (leak), % · SYNTHETIC",labelpad=14)
for side in ("top","right","left","bottom"):ax.spines[side].set_visible(False)
ax.tick_params(length=0);fig.tight_layout()
for ext in ("png","pdf"):fig.savefig(OUT/("chart_b1_leak."+ext))
plt.close(fig)
(OUT/"provenance.json").write_text(json.dumps({"sources":{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [E1,B1]},"rows_real":28,"synthetic_labels":labels,"changes":"Typography, palette, marker shapes and direct labelling only. Original CSV values, intervals, noise-band rule and axis ranges preserved."},indent=2))
print(OUT)

