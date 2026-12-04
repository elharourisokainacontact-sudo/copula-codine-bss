import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from repo_bootstrap import REPO_ROOT

from common import *
import argparse

if __name__ == "__main__":
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['A','B12','B3','reruns'],required=True);a=p.parse_args()
    assert json.loads((OUT/'replay_validation.json').read_text())['passed']
    def launch(script,args,tag):
        r=subprocess.run([sys.executable,'-B',str(OUT/script),*args],capture_output=True,text=True)
        path=OUT/'execution_logs'/f'{tag}.log';path.parent.mkdir(exist_ok=True)
        with path.open('x',encoding='utf8') as f:f.write(r.stdout+'\n'+r.stderr)
        print(r.stdout,r.stderr,flush=True)
        if r.returncode:raise RuntimeError(f'{tag} failed ({r.returncode}); campaign stopped')
    def newblock():
        files=list((OUT/'blocks').glob('block_*.json')) if (OUT/'blocks').exists() else []
        index=max([int(x.stem.split('_')[1]) for x in files],default=-1)+1
        launch('reference.py',['--block',str(index)],f'block_{index:04}')
        return index
    def execute(task,cell,seed,method,attempt,block):
        tag=f'{task}_{cell}_{method}_seed{seed}_attempt{attempt}'
        launch('worker_v2.py',['--task',task,'--cell',cell,'--seed',str(seed),'--method',method,'--attempt',str(attempt),'--block',str(block)],tag)
    if a.phase!='reruns':
        cells={'A':['C1','C2','C3','C4'],'B12':['C1','C2'],'B3':['C3']}[a.phase];task='A' if a.phase=='A' else 'B'
        if a.phase=='B3':
            gate=json.loads((OUT/'B3_time_estimate.json').read_text())
            assert gate['estimated_remaining_seconds']<=14400 or (OUT/'B3_user_approval.json').exists()
        for cell in cells:
            for seed in P['seeds']:
                block=newblock()
                methods=['codine','ccca'] if task=='A' and block%2==0 else ['ccca','codine'] if task=='A' else ['ccca']
                for method in methods:execute(task,cell,seed,method,0,block)
    else:
        blocks={j['block']:j for j in [json.loads(f.read_text()) for f in (OUT/'blocks').glob('*.json')]}
        refmedian=float(np.median([blocks[k]['total_s'] for k in [0,1,2]]))
        rows=[json.loads(f.read_text()) for f in (OUT/'runs').glob('*/run.json')]
        assert all(r['attempt']==0 for r in rows),'Do not restart rerun phase blindly'
        strata={}
        for r in rows:strata.setdefault((r['task'],r['cell'],r['method']),[]).append(r['total_s'])
        medians={k:float(np.median(v)) for k,v in strata.items()};status=[]
        for r in rows:
            key=(r['task'],r['cell'],r['method'])
            reasons=[]
            if blocks[r['block']]['total_s']>1.25*refmedian:reasons.append('reference_over_1.25')
            if r['total_s']>2*medians[key]:reasons.append('run_over_2')
            record=dict(tag=r['tag'],valid_timing=not reasons,reasons=reasons,selected_tag=r['tag'])
            if reasons:
                for attempt in [1,2,3]:
                    block=newblock();execute(r['task'],r['cell'],r['seed'],r['method'],attempt,block)
                    tag=f'{r["task"]}_{r["cell"]}_{r["method"]}_seed{r["seed"]}_attempt{attempt}'
                    rr=json.loads((OUT/'runs'/tag/'run.json').read_text());br=json.loads((OUT/'blocks'/f'block_{block:04}.json').read_text())
                    match={k:dict(SNR_difference=v['SNR']-r['scores'][k]['SNR'],within_1e_6=abs(v['SNR']-r['scores'][k]['SNR'])<=1e-6) for k,v in rr['scores'].items()}
                    if not all(x['within_1e_6'] for x in match.values()):
                        dump(OUT/'rerun_recovery_failure.json',dict(initial=r['tag'],rerun=tag,matches=match));raise RuntimeError('Recovery changed on timing rerun')
                    valid=br['total_s']<=1.25*refmedian and rr['total_s']<=2*medians[key]
                    record.setdefault('reruns',[]).append(dict(tag=tag,valid_timing=valid,recovery_checks=match,output_bit_identical=r['output_hashes']==rr['output_hashes']))
                    if valid:record['selected_tag']=tag;break
                else:
                    dump(OUT/'timing_validity_incomplete.json',dict(records=status+[record]));raise RuntimeError('Three invalid timing reruns')
            status.append(record)
        dump(OUT/'timing_validity.json',dict(reference_initial_median=refmedian,initial_time_medians={str(k):v for k,v in medians.items()},records=status))
    print('PHASE COMPLETE',a.phase,flush=True)
