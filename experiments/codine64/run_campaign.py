import argparse, subprocess, time, os, datetime, signal
from common import *
import summarize

def launch(case, replay=False):
    out=ROOT/('validation' if replay else 'outputs');stem=case+('_replay32' if replay else '')
    dest=out/(stem+'.json')
    if dest.exists():
        row=json.loads(dest.read_text(encoding='utf-8'))
        if row.get('status')=='MISMATCH':raise RuntimeError('MISMATCH '+case)
        if row.get('status') not in ['running','interrupted']:
            if replay:assert row.get('status')=='completed',row
            print('SKIP',stem,row.get('status'),flush=True);return
        if row.get('status')=='running':
            import psutil
            if psutil.pid_exists(row.get('pid',-1)):raise RuntimeError('Existing live worker '+case)
        atomic_json(out/(stem+f'_previous_{time.time_ns()}.json'),row)
    cmd=[sys.executable,'-B','-u',str(ROOT/'run_case.py'),'--case',case]
    if replay:cmd.append('--replay32')
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',OMP_NUM_THREADS='6',MKL_NUM_THREADS='6')
    log=ROOT/'logs'/(stem+'.log')
    with log.open('a',encoding='utf-8') as f:
        f.write('\nSTART '+datetime.datetime.now().isoformat()+'\n');f.flush()
        child=subprocess.Popen(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,env=env)
        print('LAUNCH',stem,'pid',child.pid,flush=True)
        try:
            rc=child.wait(timeout=manifest()['timeout_seconds'])
        except (subprocess.TimeoutExpired,KeyboardInterrupt) as exc:
            child.terminate();child.wait(timeout=30)
            row=json.loads(dest.read_text(encoding='utf-8')) if dest.exists() else dict(case_id=case)
            row.update(status='timeout' if isinstance(exc,subprocess.TimeoutExpired) else 'interrupted',error=repr(exc))
            atomic_json(dest,row)
            if isinstance(exc,KeyboardInterrupt):raise
            rc=0
    if not dest.exists():
        c=next(x for x in manifest()['cases'] if x['case_id']==case)
        atomic_json(dest,dict(case_id=case,experiment=c['experiment'],N=c['N'],seed=c['seed'],status='failed',error=f'worker exit {rc}; see log'))
    row=json.loads(dest.read_text(encoding='utf-8'))
    print('RESULT',stem,row.get('status'),row.get('SNR(dB)'),row.get('time_total(s)'),flush=True)
    if replay and row.get('status')!='completed':raise RuntimeError('Float32 replay failed: '+case)
    if row.get('status') in ['MISMATCH','validation_failed']:raise RuntimeError(row.get('error',case))

def main():
    p=argparse.ArgumentParser();p.add_argument('--all',action='store_true');p.add_argument('--status',action='store_true');p.add_argument('--case');p.add_argument('--validate-only',action='store_true');args=p.parse_args()
    if args.status:
        summarize.main();return
    assert args.all or args.case or args.validate_only,'Specify --all, --case, --status, or --validate-only'
    verify_protected()
    assert json.loads((ROOT/'validation/cpu_checks.json').read_text())['status']=='PASS'

    for cid in ['exp1_n4000_seed0','exp2_n4000_seed0','exp3_n1000_seed0']:launch(cid,True)
    if args.validate_only:return
    wanted=[c['case_id'] for c in manifest()['cases'] if args.all or c['case_id']==args.case]
    assert wanted
    for cid in wanted:
        launch(cid)
        summarize.main()
    verify_protected()
    print('CAMPAIGN FINISHED',flush=True)

if __name__=='__main__':main()
