import json,csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiment import POLICIES,FAMILIES,Net,dataset,corrupt,ROOT
import torch
R=ROOT/'results'; P=ROOT/'paper'; (P/'figures').mkdir(exist_ok=True)
runs=[json.loads(p.read_text()) for p in sorted(R.glob('*_*_*.json'))]
assert len(runs)==24, f'Expected 24 runs, got {len(runs)}'
rows=[]
for r in runs:
    assert len(r['metrics'])==19 and len(r['history'])==5
    for m in r['metrics']: rows.append({k:r[k] for k in ['dataset','seed','policy']}|m)
with (R/'all_metrics.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def vals(d,p,group,metric='accuracy'):
    fam={'clean':['clean'],'seen':FAMILIES[:3],'heldout':FAMILIES[3:],'all':FAMILIES}.get(group,[group])
    return np.array([np.mean([m[metric] for m in r['metrics'] if m['family'] in fam]) for r in runs if r['dataset']==d and r['policy']==p])
def cell(v,scale=100):return f'{np.mean(v)*scale:.2f} $\\pm$ {np.std(v,ddof=1)*scale:.2f}'
summary={}
for d in ['mnist','fashion']:
    summary[d]={p:{g:{'mean':float(vals(d,p,g).mean()),'sd':float(vals(d,p,g).std(ddof=1)),'seed_values':vals(d,p,g).tolist()} for g in ['clean','seen','heldout','all']+FAMILIES} for p in POLICIES}
(R/'summary.json').write_text(json.dumps(summary,indent=2))
head='\\begin{tabular}{llrrrr}\\toprule\nDataset & Policy & Clean & Seen family & Held-out & All corr.\\\\\\midrule\n'
for d in ['mnist','fashion']:
    for p in POLICIES:head+=('MNIST' if d=='mnist' else 'Fashion')+' & '+p+' & '+' & '.join(cell(vals(d,p,g)) for g in ['clean','seen','heldout','all'])+' \\\\\n'
head+='\\bottomrule\\end{tabular}'
(P/'main_table.tex').write_text(head)
family='\\begin{tabular}{llrrrrrr}\\toprule\nDataset & Policy & Gaussian & Brightness & Contrast & Blur & Shift & Occlusion\\\\\\midrule\n'
for d in ['mnist','fashion']:
    for p in POLICIES: family+=d+' & '+p+' & '+' & '.join(cell(vals(d,p,g)) for g in FAMILIES)+' \\\\\n'
family+='\\bottomrule\\end{tabular}'
(P/'family_table.tex').write_text(family)
full=''
for d in ['mnist','fashion']:
    full+='\\begin{table*}[t]\\centering\\scriptsize\\renewcommand{\\arraystretch}{0.92}\n\\caption{Complete '+d+' test results: accuracy in percent, NLL in nats and ECE in percent. Each entry is mean $\\pm$ sample standard deviation across three training seeds.}\\label{tab:full-'+d+'}\n\\begin{tabular}{llrrrr}\\toprule\nCondition & Metric & clean policy & noise policy & photo policy & mixture policy\\\\\\midrule\n'
    for family0 in ['clean']+FAMILIES:
        for sev in ([0] if family0=='clean' else [1,2,3]):
            for metric in ['accuracy','nll','ece']:
                data=[]
                for p in POLICIES:
                    vs=[m[metric] for r in runs if r['dataset']==d and r['policy']==p for m in r['metrics'] if m['family']==family0 and m['severity']==sev]
                    data.append(cell(np.array(vs),1 if metric=='nll' else 100))
                full+=f'{family0} {sev} & {metric} & '+' & '.join(data)+' \\\\\n'
    full+='\\bottomrule\\end{tabular}\\end{table*}\n'
(P/'full_tables.tex').write_text(full.replace(r'\centering\small',r'\centering\scriptsize\renewcommand{\arraystretch}{0.92}').replace('table*','table').replace('[t]','[!ht]').replace(r'\end{table}',r'\end{table}\clearpage'))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(1,2,figsize=(10,3.2),sharey=True)
for ax,d in zip(axs,['mnist','fashion']):
    for j,p in enumerate(POLICIES):
        means=[vals(d,p,g).mean()*100 for g in FAMILIES]; errs=[vals(d,p,g).std(ddof=1)*100 for g in FAMILIES]
        ax.errorbar(np.arange(6)+(j-1.5)*.12,means,yerr=errs,fmt='o',capsize=2,label=p,markersize=4)
    ax.set_xticks(range(6),['Gaussian','Bright.','Contrast','Blur','Shift','Occl.']);ax.set_title('MNIST' if d=='mnist' else 'Fashion-MNIST');ax.grid(axis='y',alpha=.2)
axs[0].set_ylabel('Accuracy (%)');axs[1].legend(ncol=2,fontsize=8,loc='lower left');fig.tight_layout();fig.savefig(P/'figures/families.pdf');plt.close(fig)
fig,axs=plt.subplots(2,3,figsize=(10,5.1),sharex=True)
for i,d in enumerate(['mnist','fashion']):
    for j,g in enumerate(['gaussian','brightness','contrast']):
        ax=axs[i,j]
        for p in POLICIES:
            means=[]
            for sev in [1,2,3]:means.append(np.mean([m['accuracy'] for r in runs if r['dataset']==d and r['policy']==p for m in r['metrics'] if m['family']==g and m['severity']==sev])*100)
            ax.plot([1,2,3],means,'o-',label=p,markersize=3)
        ax.set_title(d+' / '+g);ax.set_xticks([1,2,3]);ax.grid(alpha=.2)
        if i==1:ax.set_xlabel('Severity')
        if j==0:ax.set_ylabel('Accuracy (%)')
axs[0,0].legend(fontsize=7);fig.tight_layout();fig.savefig(P/'figures/severity.pdf');plt.close(fig)
# Reconstruct corruption examples with the identical implementation, not generated imagery.
_,_,te,_=dataset('fashion');x=te[:1].float().unsqueeze(1)/255
fig,axs=plt.subplots(1,7,figsize=(10,1.9))
for ax,g in zip(axs,['clean']+FAMILIES):
    image=corrupt(x,g,2,torch.Generator().manual_seed(9002)) if g!='clean' else x
    ax.imshow(image[0,0],cmap='gray',vmin=0,vmax=1);ax.set_title(g,fontsize=8);ax.axis('off')
fig.tight_layout();fig.savefig(P/'figures/examples.pdf');plt.close(fig)
print(json.dumps(summary,indent=2));print('TOTAL TRAIN SECONDS',sum(r['train_seconds'] for r in runs))
