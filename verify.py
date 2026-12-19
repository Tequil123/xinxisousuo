from pathlib import Path
import csv,json,itertools
import numpy as np
import torch
from experiment import ROOT,Net,dataset,corrupt,FAMILIES,evaluate

torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
r=ROOT/'results';config=json.loads((r/'config.json').read_text());a=config['args']
assert (r/'experiment_snapshot.py').read_text()==(ROOT/'experiment.py').read_text()
maxerr=0.;count=0
for name in a['datasets']:
 tr,ty,te,ey=dataset(name);s=np.load(r/f'{name}_indices.npz')
 assert len(s['train'])==10000 and len(s['val'])==2000 and len(s['test'])==3000
 assert not np.intersect1d(s['train'],s['val']).size
 assert len(np.unique(s['test']))==3000
 tx=te[s['test']].float().unsqueeze(1)/255;yt=ey[s['test']].long()
 for seed,pol in itertools.product(a['seeds'],a['policies']):
  v=json.loads((r/f'{name}_{seed}_{pol}.json').read_text())
  assert len(v['history'])==5 and len(v['metrics'])==19
  assert v['best_epoch']==min(v['history'],key=lambda m:m['nll'])['epoch']
  assert len({(m['family'],m['severity']) for m in v['metrics']})==19
  net=Net();net.load_state_dict(torch.load(r/'checkpoints'/f'{name}_{seed}_{pol}.pt',weights_only=True))
  for m in v['metrics']:
   gen=torch.Generator().manual_seed(9000+(FAMILIES.index(m['family'])*10 if m['family']!='clean' else 0)+m['severity'])
   cx=tx if m['family']=='clean' else corrupt(tx,m['family'],m['severity'],gen)
   got=evaluate(net,cx,yt)
   for metric in ['accuracy','nll','ece']:
    err=abs(got[metric]-m[metric]);maxerr=max(maxerr,err);assert err<1e-6,(name,seed,pol,m,metric,err)
   count+=1
rows=list(csv.DictReader((r/'all_metrics.csv').open()));assert len(rows)==456
report={'status':'PASS','runs':24,'checkpoints':24,'evaluation_records':count,'metric_values':count*3,'max_checkpoint_reevaluation_difference':maxerr,'split_disjointness':'PASS','best_epoch_selection':'PASS','source_snapshot':'MATCH','scope':'Functional reproducibility; not an independent replication or a scientific acceptance verdict.'}
(ROOT/'reviews'/'verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
