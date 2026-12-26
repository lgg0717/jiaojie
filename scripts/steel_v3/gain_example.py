"""An exact two-edge action grid for the methods section, with no fitted or external values."""
from pathlib import Path
import os
ROOT=Path(__file__).resolve().parents[2];Q=ROOT/'reports/steel_v3/independent'
os.environ['MPLCONFIGDIR']=str(ROOT/'runs/steel_v3/doc_review/mpl')
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.font_manager import FontProperties
import matplotlib.colors as colors
from matplotlib.ticker import PercentFormatter
from scripts.steel_v3.severstal_summary import table,emit
import numpy as np,io
from fractions import Fraction
F=FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
mpl.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'xtick.labelsize':9,'ytick.labelsize':9,
                     'axes.edgecolor':'#728492','axes.labelcolor':'#173949','xtick.color':'#233D4B','ytick.color':'#233D4B',
                     'axes.unicode_minus':False,'svg.hashsalt':'two_edge_geometry','text.color':'#173949'})
def iou(t,b):
    # B has integer width 500 and height 100, G from (35,12) through (485,108), half-open.
    top=-t;bot=100+b
    overlap=max(0,min(bot,108)-max(top,12))*450
    return Fraction(overlap,(bot-top)*500+450*96-overlap)
def compute():
    moves=list(range(-20,21,4))
    z0=iou(0,0)
    results=[]
    for upper in moves:
        for lower in moves:
            delta=iou(upper,lower)-z0;reward=delta-Fraction(4,10000)*(abs(upper)+abs(lower))
            results.append(dict(upper_pct=upper,lower_pct=lower,iou=float(iou(upper,lower)),delta=float(delta),net=float(reward)))
    best=max(results,key=lambda x:x['net'])
    assert (best['upper_pct'],best['lower_pct'])==(-12,8)
    table(Q/'gain_example.csv',results)
    print('J',float(z0),'best',best,'range',min(x['net'] for x in results),max(x['net'] for x in results))
    return np.array([x['net'] for x in results]).reshape(11,11)
def plot():
    y=compute();fig=plt.figure(figsize=(7.1,2.72),dpi=300)
    a=fig.add_axes([.035,.19,.451,.65]);a.set_xlim(-42,545);a.set_ylim(144,-43);a.set_axis_off()
    a.add_patch(Rectangle((0,0),500,12,facecolor='#f5ba89'))
    a.add_patch(Rectangle((0,100),500,8,facecolor='#89d1bd'))
    a.add_patch(Rectangle((0,0),500,100,fill=False,ec='#254a68',lw=1.7))
    a.add_patch(Rectangle((35,12),450,96,fill=False,ec='#007965',lw=1.8,ls=(0,(4,2))))
    a.text(-16,-20,'B',size=11,color='#254a68',weight='bold')
    a.text(45,40,'G',size=11,color='#007965',weight='bold')
    a.text(245,63,'500 × 100',ha='center',size=10)
    a.annotate('上侧内收 12',xy=(313,6),xytext=(340,-21),fontsize=10,fontproperties=F,ha='center',
               arrowprops=dict(arrowstyle='->',color='#93431c'),color='#93431c')
    a.annotate('下侧外扩 8',xy=(208,104),xytext=(231,140),fontsize=10,fontproperties=F,ha='center',
               arrowprops=dict(arrowstyle='->',color='#006451'),color='#006451')
    fig.text(.036,.905,'(a)　原框与目标框',fontproperties=F,fontsize=11)
    fig.text(.038,.059,'实线为原框 B，虚线为目标框 G',fontproperties=F,fontsize=9)
    b=fig.add_axes([.581,.222,.277,.64])
    cmap=colors.LinearSegmentedColormap.from_list('net',['#c3764f','#fcf6ef','#1a8278'])
    mesh=b.imshow(y,extent=(-22,22,-22,22),origin='lower',cmap=cmap,aspect='auto',
                  norm=colors.TwoSlopeNorm(vmin=-.4,vcenter=0,vmax=.20))
    b.plot([0],[0],'o',mfc='white',mec='#111827',ms=5);b.plot([8],[-12],'*',mfc='white',mec='#102331',mew=.8,ms=11)
    b.set_xticks([-20,-12,0,8,20]);b.set_yticks([-20,-12,0,12,20])
    b.set_xlabel('下侧位移（%）',fontproperties=F,fontsize=9,labelpad=2)
    b.set_ylabel('上侧位移（%）',fontproperties=F,fontsize=9,labelpad=1)
    b.tick_params(pad=1,length=2)
    c=fig.add_axes([.88,.222,.018,.64]);cb=fig.colorbar(mesh,cax=c,ticks=[-.4,-.2,0,.2]);cb.ax.tick_params(pad=2,length=2)
    fig.text(.563,.905,'(b)　121 个动作的净收益',fontproperties=F,fontsize=11)
    for kind in ['png','svg']:
        o=io.BytesIO()
        fig.savefig(o,format=kind,dpi=320,facecolor='white',metadata=({'Date':None} if kind=='svg' else {}))
        emit(Q/('双边动作示例.'+kind),o.getvalue())
    plt.close(fig)
if __name__=='__main__':plot()

