"""Render the full CNN (Table III, E) as a vector diagram and 600 dpi PNG."""
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,FancyBboxPatch
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42})
fig,ax=plt.subplots(figsize=(11.2,4.65))
fig.subplots_adjust(0,0,1,1)
ax.set(xlim=(0,1120),ylim=(465,0));ax.axis("off")
conv,bn,tanh,pool,drop,proj,dense='#538e83','#658acb','#805f00','#006db4','#817e80','#10605b','#9b7400'
def label(x,y,s,size=13,c='black',rot=0,ha="center"):
    ax.text(x,y,s,ha=ha,va='center',fontsize=size,color=c,rotation=rot)
def box(x,y,w,h,c,txt='',size=13,rot=0):
    ax.add_patch(Rectangle((x,y),w,h,color=c,lw=0))
    if txt:label(x+w/2,y+h/2,txt,size,'white',rot)
def outline(x,y,w,h,c,rad=12):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size='+str(rad),ec=c,fill=False,lw=1,ls=(0,(4,3))))
def arrow(x,t,y=320,u=320):
    ax.annotate('',(t,u),(x,y),arrowprops=dict(arrowstyle='-|>',lw=1.15,color='k',shrinkA=0,shrinkB=0))
def bars(x,items,y=229,h=182):
    for i,(c,s) in enumerate(items):box(x+26*i,y,25,h,c,s,13,-90)
for y in (49,260):
    for j in range(6):box(6+j*5,y+j*5,72,66,str(.94-.06*j))
for j,s in enumerate(['Terrain','Smoothed Terrain','Land cover type','Crustal thickness','Sediment thickness','Moho depth']):
    label(122,31+25*j,'•   '+s,13,ha='left')
for j,(c,s,t) in enumerate([(conv,'Conv1','kernel size=3  stride=1  padding=1'),(pool,'Pooling','kernel size=2  stride=2'),(proj,'Conv2','kernel size=1  stride=1')]):
    box(661,14+55*j,102,33,c,s,14);label(774,31+55*j,t,13,ha='left')
arrow(103,145)
bars(146,[(conv,'Conv1'),(tanh,'Tanh'),(bn,'BN')])
pd=[(pool,'Pooling'),(drop,'Dropout (0.2)')]
arrow(224,276);bars(277,pd);arrow(329,390)
outline(345,30,291,389,'#4e77dc',32);label(490,13,'residual block',14)
bars(391,[(conv,'Conv1'),(bn,'BN'),(tanh,'Tanh'),(conv,'Conv1'),(bn,'BN')])
bars(391,[(proj,'Conv2'),(bn,'BN')],41,181)
for i,s in enumerate(['kernel size=1','stride=1','36×36×32']):label(522,56+26*i,s,14)
ax.plot([359,359,390],[320,132,132],color='k',lw=1.1)
ax.plot([444,555],[132,132],color='k',lw=1.1)
arrow(555,555,132,308);ax.plot([521,544],[320,320],color='k',lw=1.1)
label(555,319,'⊕',16);arrow(566,585);bars(586,[(tanh,'Tanh')])
arrow(611,656);bars(657,pd);arrow(709,727)
outline(728,229,37,182,'#4e77dc',7);label(746,320,'18×18×64',13,rot=-90)
arrow(766,785);bars(786,pd);arrow(838,850)
bars(851,[('#647f9f','Flatten')]);box(800,183,127,26,dense,'Position (3)')
arrow(905,905,210,308);ax.plot([876,894],[320,320],color='k',lw=1)
label(905,318,'∥',14);arrow(914,926)
outline(920,220,90,199,'#d97038')
bars(926,[(dense,'FC1 (256)'),(tanh,'Tanh'),(drop,'Dropout (0.2)')])
arrow(1004,1023);outline(1024,220,49,199,'#d97038',8)
label(1037,320,'FC2 (128) + Tanh',11.8,rot=-90);label(1059,320,'Dropout (0.1)',11.8,rot=-90)
arrow(1073,1089);bars(1090,[(dense,'residual gravity')])
for x,t in [(57,'72×72×13'),(183,'72×72×16'),(301,'36×36×16'),(469,'36×36×32'),(682,'18×18×32'),(811,'9×9×64'),(947,'(5184+3)×256'),(1081,'128×1')]:label(x,446,t,13.5)
out=Path(sys.argv[1]) if len(sys.argv)>1 else Path('Fig2')
for ext in ('.png','.pdf'):fig.savefig(out.with_suffix(ext),dpi=600)

