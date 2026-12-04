import csv, json, statistics, math
from collections import defaultdict
from common import *

def write_csv(path, rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    temporary=path.with_suffix('.csv.tmp')
    with temporary.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in rows:w.writerow({k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in r.items()})
    temporary.replace(path)

def main():
    info=manifest();runs=[];paired=[];groups=defaultdict(list);differences=defaultdict(list)
    for c in info['cases']:
        p=ROOT/'outputs'/(c['case_id']+'.json')
        r=json.loads(p.read_text(encoding='utf-8')) if p.exists() else dict(case_id=c['case_id'],experiment=c['experiment'],N=c['N'],seed=c['seed'],status='remaining')
        runs.append(r)
        for old in c['comparison_rows']:
            row=dict(experiment=c['experiment'],N=c['N'],seed=c['seed'],method=old['method_series'],status='archived',
                     **{k:float(old[k]) for k in ['SNR(dB)','|r|','MSE','Amari','time_total(s)']})
            if old.get('peak_cuda_allocated_bytes'):row['peak_cuda_allocated_GiB']=float(old['peak_cuda_allocated_bytes'])/2**30
            if c['experiment']==3 and old['Method']=='Copula-CODINE BSS':
                resource=json.loads((REV/f"table7_resources/codine_n{c['N']}_seed{c['seed']}.json").read_text())
                row['peak_cuda_allocated_GiB']=resource['cuda_peak']['allocated']/2**30
            paired.append(row);groups[(c['experiment'],c['N'],row['method'])].append(row)
        if r['status']=='completed':
            row=dict(experiment=c['experiment'],N=c['N'],seed=c['seed'],method='Copula-CODINE float64 (new)',status='completed',
                     **{k:r[k] for k in ['SNR(dB)','|r|','MSE','Amari','time_total(s)']},peak_cuda_allocated_GiB=r['peak_cuda_allocated_bytes']/2**30)
            paired.append(row);groups[(c['experiment'],c['N'],row['method'])].append(row)
            old=next(x for x in c['comparison_rows'] if x['Method']=='Copula-CODINE BSS')
            differences[(c['experiment'],c['N'])].append(dict(seed=c['seed'],snr=r['SNR(dB)']-float(old['SNR(dB)']),time_ratio=r['time_total(s)']/float(old['time_total(s)'])))
    write_csv(ROOT/'outputs/runs_codine64.csv',runs)
    write_csv(ROOT/'outputs/paired_comparison.csv',paired)
    complete=sum(r['status']=='completed' for r in runs);failed=sum(r['status'] not in ['completed','remaining','running'] for r in runs)
    print(f'STATUS completed={complete}/30 failed={failed} remaining={sum(r["status"]=="remaining" for r in runs)} running={sum(r["status"]=="running" for r in runs)}',flush=True)
    return runs

if __name__=='__main__':main()
