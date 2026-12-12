"""Reproduce the data figures for the manual validation. No synthetic microscopy data."""
from pathlib import Path
import argparse
import numpy as np
import csv
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib import font_manager
from matplotlib.colors import to_rgb

parser=argparse.ArgumentParser()
parser.add_argument("--project",type=Path,default=Path.cwd())
parser.add_argument("--results",type=Path,required=True)
parser.add_argument("--out",type=Path,required=True)
arg=parser.parse_args()
val=arg.results
art=arg.out
art.mkdir(exist_ok=True,parents=True)
def rows(n):
    with (val/(n+'.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
qc={r['field_id']:r for r in rows('annotation_qc')}
def read(p,flag=-1):
    return cv2.imdecode(np.frombuffer(Path(p).read_bytes(),np.uint8),flag)
def raw(fid):
    return read(arg.project/qc[fid]['tiff_path'],0)
def line(fid,m):
    return read(val/'lines'/m/(fid+'.png'))>0
def labels(fid,m):
    return read(val/'regions'/m/(fid+'.png'))
names={f.name for f in font_manager.fontManager.ttflist}
font=next(s for s in ('Arial','Liberation Sans','DejaVu Sans') if s in names)
plt.rcParams.update({'font.family':font,'font.size':7.5,'pdf.fonttype':42,'ps.fonttype':42,
                     'axes.linewidth':.55,'savefig.facecolor':'white','text.color':'#111111',
                     'xtick.major.width':.55,'xtick.major.size':2.5})
colors={'Normal':'#1B5980','Pathological':'#A64D22'}
def emit(fig,name,vector=False):
    fig.savefig(art/(name+'.png'),dpi=600)
    if vector:
        fig.savefig(art/(name+'.pdf'),metadata={'Title':'Enclosure recovery in manually traced fields'})
    plt.close(fig)

def paired():
    t=rows('per_field')
    fids=[r['field_id'] for r in t if r['method']=='revised']
    stats={(r['field_id'],r['method']):r for r in t}
    fig=plt.figure(figsize=(5.62,3.62))
    for j,(metric,title,x) in enumerate([('region_f1','Enclosure F1',.161),('pq','Panoptic quality',.596)]):
        ax=fig.add_axes([x,.185,.378,.688])
        ax.set_xlim(.73,1.006)
        ax.set_xticks([.75,.8,.85,.9,.95,1.0],[f'{v:.2f}' for v in [.75,.8,.85,.9,.95,1.0]])
        ax.set_ylim(10.25,-.68)
        ax.set_yticks([])
        for s in ['left','top','right']:
            ax.spines[s].set_visible(False)
        ax.grid(axis='x',color='#d9e0e3',lw=.42)
        ax.axhline(4.76,lw=.55,color='#aebdc5')
        for i,fid in enumerate(fids):
            r=stats[fid,'revised']
            col=colors[r['analysis_group']]
            y=i+.55*(i>=5)
            a,b=float(stats[fid,'baseline'][metric]),float(r[metric])
            if j==0:
                ax.text(.722,y,fid,ha='right',va='center',color='#222222',fontsize=7.5)
            ax.plot([a,b],[y,y],lw=1.05,color=col,zorder=2)
            ax.plot(a,y,'o',markeredgecolor=col,mfc='white',ms=5.4,mew=.85,zorder=3)
            ax.plot(b,y,'D',markeredgecolor='white',mfc=col,ms=3.35,mew=.25,zorder=4)
        fig.text(x-.071,.942,'AB'[j],fontsize=11,va='center')
        fig.text(x+.015,.942,title,va='center',fontsize=9)
    for y,group in [(.707,'Normal'),(.356,'Pathological')]:
        fig.text(.025,y,group,rotation=90,ha='center',va='center',fontsize=8,color=colors[group])
    legend=[Line2D([],[],color='#35444d',lw=0,marker='o',ms=5.4,mfc='white',mew=.85,label='Baseline'),
            Line2D([],[],color='#35444d',lw=0,marker='D',ms=3.35,mew=.25,label='Revised')]
    fig.legend(handles=legend,frameon=False,loc='lower center',ncol=2,fontsize=7.8,
               handlelength=1.0,handletextpad=.5,bbox_to_anchor=(.55,.005))
    emit(fig,'Figure_10',True)

def image_axis(fig,rect,gray):
    ax=fig.add_axes(rect)
    ax.imshow(gray,cmap='gray',vmin=0,vmax=255,interpolation='nearest')
    ax.set_axis_off()
    return ax

def overlay(ax,mask,color,alpha=1):
    img=np.zeros(mask.shape+(4,),np.float32)
    img[mask,:3]=to_rgb(color);img[mask,3]=alpha
    ax.imshow(img,interpolation='nearest')

def bar(ax,span):
    n=int(round(ax.get_xlim()[1]+.5))
    x=.055*n;y=.939*n
    for col,lw in [('black',2.7),('white',1.6)]:
        ax.plot([x,x+span],[y,y],lw=lw,solid_capstyle='butt',color=col)

def local_loops():
    # Identical 101 x 101 pixel crops for all three views of a given loop.
    areas=[('9254-1',30),('9409-7',39),('9415-4',16),('9254-1',28)]
    meta={(p['field_id'],int(p['ref_id'])):p for p in rows('region_pairs') if p['method']=='revised' and p['ref_id']}
    W=5.62;size=1.56;gap=.072;H=4*size+gap*3+.27
    fig=plt.figure(figsize=(W,H))
    for i,(fid,rid) in enumerate(areas):
        row=meta[fid,rid]
        x=round(float(row['ref_x']))-50;y=round(float(row['ref_y']))-50
        sl=np.s_[y:y+101,x:x+101]
        crop=raw(fid)[sl]
        assert crop.shape==(101,101)
        top=H-.26-(size+gap)*i
        fig.text(.015, (top-.085)/H,'ABCD'[i],fontsize=11,va='center')
        fig.text(.752/W, (top-size/2)/H,
                 fid+'\n'+format(int(row['ref_area']),',')+' px²\n'+
                 ('Matched' if row['status']=='TP' else 'Missed'),
                 va='center',ha='right',fontsize=7.3,linespacing=1.44)
        for j,(title,m) in enumerate([('ZO-1 fluorescence',None),('Manual trace','manual'),('Revised skeleton','revised')]):
            left=.795+(size+gap)*j
            ax=image_axis(fig,[left/W,(top-size)/H,size/W,size/H],crop)
            if i==0:
                fig.text((left+size/2)/W,1-.115/H,title,va='center',ha='center',fontsize=8.2)
            if m:
                overlay(ax,line(fid,m)[sl],'#ff962d' if j==1 else '#00cfff')
            else:
                bar(ax,20)
    emit(fig,'Figure_11')

def enclosure():
    fid='9414-3'
    sl=np.s_[1120:1645,266:791]
    gray=raw(fid)[sl]
    W=6.12;size=2.98;H=6.67
    fig=plt.figure(figsize=(W,H))
    for i,(title,m,target) in enumerate([('ZO-1 fluorescence',None,None),
                                        ('Manual trace','manual',48),
                                        ('Baseline','baseline',37),
                                        ('Revised skeleton','revised',44)]):
        left=.025+(i%2)*3.09
        top=H-.275-(i//2)*3.39
        ax=image_axis(fig,[left/W,(top-size)/H,size/W,size/H],gray)
        fig.text(left/W,(top+.14)/H,'ABCD'[i],fontsize=11,va='center')
        fig.text((left+.25)/W,(top+.14)/H,title,fontsize=8.6,va='center')
        if m:
            overlay(ax,labels(fid,m)[sl]==target,'#66cb90',.34)
            overlay(ax,line(fid,m)[sl],'#ff982d' if i==1 else '#00ccff')
        bar(ax,100)
    emit(fig,'Figure_C.2')

paired()
if (val/'lines').exists() and (val/'regions').exists():
    local_loops()
    enclosure()
else:
    print('Quantitative figure only. Microscopy figures require image and label maps.')
