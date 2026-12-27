"""从正式逐图预测重建图表，不做训练或再次推理。"""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import (precision_recall_fscore_support, confusion_matrix,
                             roc_auc_score, roc_curve, f1_score)
from dataset import CLASS_NAMES as N, load_split, read_json

ROOT = Path(__file__).resolve().parent
R = ROOT/'report'
IDS = ['run_001', 'run_002', 'run_003']
COL = ['#17629B','#008476','#CE5329','#6645B1','#A52768','#856008','#366E17','#426583']
INK = '#142D42'
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','DejaVu Sans'],
                     'axes.unicode_minus':False, 'text.color':INK, 'axes.labelcolor':INK,
                     'axes.edgecolor':'#ABC0CC','xtick.color':INK,'ytick.color':INK,
                     'axes.spines.right':False, 'axes.spines.top':False})

def csvfile(path, head, rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w = csv.writer(f)
        w.writerow(head)
        w.writerows(rows)

def save(fig, path):
    fig.savefig(path, dpi=210, bbox_inches='tight', pad_inches=0.2)
    plt.close(fig)

def draw(mid, folder, y, pred, p, aucs, m):
    cm = confusion_matrix(y, pred, labels=range(8))
    norm = cm / cm.sum(1, keepdims=True)
    fig, a = plt.subplots(figsize=(10.4,9.2))
    cmap = LinearSegmentedColormap.from_list('green', ['#F1F6F8','#A1D7D3','#00645F'])
    a.imshow(norm**.55, cmap=cmap, vmin=0, vmax=1)
    a.set_xticks(range(8), N, rotation=25, ha='right')
    a.set_yticks(range(8), N)
    a.set(xlabel='预测类别', ylabel='真实类别')
    a.set_title(f'{mid}    混淆矩阵    /    测试集 {len(y):,} 张',loc='left',fontsize=17,weight='bold',pad=32)
    a.text(0,1.015,'每格上方为图片数，下方为占该行真实样本的比例。',transform=a.transAxes)
    a.set_xticks(np.arange(9)-.5,minor=True)
    a.set_yticks(np.arange(9)-.5,minor=True)
    a.grid(which='minor',color='white',linewidth=1.8)
    a.tick_params(which='both', length=0, pad=7)
    for i,j in np.ndindex(8,8):
        color = 'white' if norm[i,j]>.5 else INK if cm[i,j] else '#8198A5'
        a.text(j,i-.12,str(cm[i,j]),ha='center',va='center',color=color,weight='bold',fontsize=12)
        a.text(j,i+.15,f'{norm[i,j]:.1%}',ha='center',va='center',color=color,fontsize=9)
    save(fig,folder/'confusion.png')
    fig,(a,b) = plt.subplots(1,2,figsize=(12,5.1))
    fig.subplots_adjust(wspace=.28,top=.79,bottom=.15,right=.76)
    fig.text(.125,.93,f'{mid}    八分类 ROC    /    One-vs-Rest',size=17,weight='bold')
    fig.text(.125,.862,f"官方测试集    ·    Macro-AUC  {m['macro_auc']:.6f}    ·    八类 AUC 等权平均")
    for i in range(8):
        fpr,tpr,_ = roc_curve(y==i,p[:,i])
        for ax in (a,b):
            ax.plot(fpr,tpr,lw=1.65,color=COL[i],label=f'{N[i]}    {aucs[i]:.5f}')
    a.plot([0,1],[0,1],ls='--',color='#A6B5C1',lw=1)
    a.set(xlim=(0,1),ylim=(0,1.01),title='完整曲线',ylabel='真正率')
    b.set(xlim=(0,.06),ylim=(.88,1.002),title='左上角局部放大')
    for ax in (a,b):
        ax.set_xlabel('假正率')
        ax.grid(alpha=.2)
    b.legend(bbox_to_anchor=(1.03,.5),loc='center left',frameon=False,title='类别及 AUC',labelspacing=1.15)
    save(fig,folder/'roc.png')

def read_run(run, images, truth):
    f = ROOT/'runs'/run/'eval'
    s = read_json(R/f'{run}_validation.json')
    d = np.loadtxt(f/'predictions.csv',skiprows=1,delimiter=',')
    if d.shape != (len(truth),11) or not np.array_equal(d[:,0],np.arange(len(truth))) or not np.array_equal(d[:,1],truth):
        raise ValueError('预测顺序或标签不符')
    y, p = truth, d[:,3:]
    pred = p.argmax(1)
    if not np.array_equal(pred,d[:,2]) or not np.allclose(p.sum(1),1) or p.min()<0:
        raise ValueError('预测概率与类别不符')
    pr,rc,f1,n = precision_recall_fscore_support(y,pred,labels=range(8),zero_division=0)
    aucs = [float(roc_auc_score(y==i,p[:,i])) for i in range(8)]
    cls = [dict(precision=float(pr[i]),recall=float(rc[i]),f1=float(f1[i]),support=int(n[i])) for i in range(8)]
    m = dict(accuracy=float((pred==y).mean()), macro_f1=float(f1.mean()),
             weighted_f1=float(f1_score(y,pred,average='weighted')),macro_auc=float(np.mean(aucs)),per_class=cls)
    (f/'metrics.json').write_text(json.dumps(m,indent=2,allow_nan=False), encoding='utf-8')
    draw(s['model'],f,y,pred,p,aucs,m)
    cm = confusion_matrix(y,pred)
    np.fill_diagonal(cm,0)
    i,j = np.unravel_index(cm.argmax(),cm.shape)
    bad = np.flatnonzero((y==i)&(pred==j))
    ids = bad[:min(4,len(bad))]
    if len(ids):
        fig,axes = plt.subplots(1,len(ids),figsize=(10,3.1),squeeze=False)
        fig.suptitle(f"{s['model']}    {N[i]} → {N[j]}    /    共 {len(bad)} 张，按测试集顺序选取前 {len(ids)} 张",fontsize=15,weight='bold')
        for ax,k in zip(axes[0],ids):
            ax.imshow(images[k],interpolation='nearest')
            ax.set_xlabel(f'索引 {k}   ·   预测概率 {p[k,j]:.1%}')
            ax.set_xticks([])
            ax.set_yticks([])
        save(fig,R/f"{s['model']}_errors.png")
    s.update({k:v for k,v in m.items() if k!='per_class'})
    s.update(correct=int((pred==y).sum()),errors=int((pred!=y).sum()),typical=f'{N[i]} → {N[j]}',count=int(cm[i,j]))
    print(run,s,flush=True)
    return s, [[run,s['model'],k,N[k],*cls[k].values(),aucs[k]] for k in range(8)]

def overview(results):
    fig,grid = plt.subplots(2,3,figsize=(13,6.8),sharex=True)
    fig.subplots_adjust(wspace=.22,hspace=.27,top=.79,bottom=.1,left=.08,right=.97)
    fig.text(.08,.93,'三组模型的训练与验证曲线',fontsize=19,weight='bold')
    fig.text(.08,.868,'圆点标记最低验证损失对应的轮次。曲线来自 B 的每轮训练记录。')
    for j,s in enumerate(results):
        h = np.genfromtxt(ROOT/'runs'/s['run_id']/'history.csv',encoding='utf-8-sig',delimiter=',',names=True)
        for ix,key in enumerate(['loss','acc']):
            a=grid[ix,j]
            for t,c,lab in [('train',COL[0],'训练集'),('val',COL[2],'验证集')]:
                a.plot(h['epoch'],h[t+'_'+key],color=c,label=lab,lw=1.8)
            a.scatter(s['epoch'],s['val_'+key],s=42,c=COL[2],edgecolor='white',zorder=4)
            a.grid(alpha=.18)
            a.set_xticks([1,5,10,15,20,25,30])
            if ix==0:
                a.set_title(f"{s['model']}    /    第 {s['epoch']} 轮",weight='bold')
            else:
                a.set_xlabel('训练轮次')
    for ix,key in enumerate(['交叉熵损失','准确率']):
        grid[ix,0].set_ylabel(key)
        limits = [ax.get_ylim() for ax in grid[ix]]
        for ax in grid[ix]:
            ax.set_ylim(0 if ix==0 else min(x[0] for x in limits),max(x[1] for x in limits) if ix==0 else 1.005)
    grid[0,2].legend(frameon=False,loc='upper right')
    save(fig,R/'curves.png')

def generate(runs=IDS):
    images, truth = load_split('test')
    results, classes = [], []
    for run in runs:
        stats, rows = read_run(run,images,truth)
        results.append(stats)
        classes.extend(rows)
    if list(runs)==IDS:
        csvfile(R/'comparison.csv', list(results[0]), [s.values() for s in results])
        csvfile(R/'per_class.csv',['run_id','model','id','类别','precision','recall','f1','support','auc'],classes)
        overview(results)
    else:
        print('只更新指定组，三组汇总请运行 python analysis_report.py')

if __name__ == '__main__':
    generate()
