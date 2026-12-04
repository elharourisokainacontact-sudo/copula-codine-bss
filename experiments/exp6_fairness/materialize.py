import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from repo_bootstrap import REPO_ROOT

from common import *
import copy
from scipy.stats import kendalltau
from experience_4.benchmark_utils import build_base_sources,generate_source_by_index
from experience_4.run_exp4_gumbel_tau_dimensionality import impose_gumbel_copula
from codine_experiment_utils import mix_and_standardize
def clone(state):
    rng=np.random.default_rng();rng.bit_generator.state=copy.deepcopy(state);return rng
def make_data(seed,d,n=20000,profile=None,cell=1,legacy_states=None):
    r=np.random.default_rng(seed) if profile is None else np.random.default_rng(np.random.SeedSequence([20261122,cell,seed]))
    states={'marginals':copy.deepcopy(r.bit_generator.state)}
    if profile is None:base=build_base_sources(n,d,r)
    else:base=np.column_stack([generate_source_by_index(i-1,n,np.arange(n,dtype=np.float64),r) for i in profile])
    states['copula']=copy.deepcopy(r.bit_generator.state if legacy_states is None else legacy_states['copula'])
    r_c=clone(states['copula']);s,meta=impose_gumbel_copula(base,r_c,.3)
    states['mixing']=copy.deepcopy(r_c.bit_generator.state if legacy_states is None else legacy_states['mixing'])
    x,ae,a=mix_and_standardize(s,clone(states['mixing']),cond_max=15)
    return dict(S=s,X=x,A_eff=ae,A=a),states
if __name__=='__main__':
    assert json.loads((OUT/'density_validation.json').read_text())['passed']
    results=[];legacy={}
    for cell,profile in P['cells'].items():
        for seed in P['seeds']:
            d=len(profile);data,states=make_data(seed,d,profile=None if cell in ['C1','C2'] else profile,cell=int(cell[1]),legacy_states=legacy.get(seed) if cell in ['C3','C4'] else None)
            if cell=='C1':legacy[seed]=states
            checks={}
            if cell in ['C1','C2']:
                archive=OUT/'data'/f'{cell}_seed{seed}.json'
                recorded=json.loads(archive.read_text(encoding='utf8'))['hashes']
                checks={k:arrsha(data[k])==recorded[k] for k in ['S','X','A_eff']}
                if not all(checks.values()):raise RuntimeError(f'PAIRING FAILED {cell} {seed}: {checks}')
            path=OUT/'data'/f'{cell}_seed{seed}.npz';npz(path,**data)
            row=dict(cell=cell,seed=seed,D=d,profile=profile,rng_states=states,hashes={k:arrsha(v) for k,v in data.items()},npz_sha256=sha(path),pairing=checks,empirical_tau=[float(kendalltau(data['S'][:,i],data['S'][:,j]).statistic) for i in range(d) for j in range(i+1,d)],mixing_condition=float(np.linalg.cond(data['A'])))
            dump(path.with_suffix('.json'),row);results.append(row)
            print(cell,seed,'paired',checks,flush=True)
    dump(OUT/'pairing_and_data.json',dict(passed=True,cases=results,script_sha256=sha(__file__)))
