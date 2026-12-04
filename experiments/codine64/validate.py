from common import *
import numpy as np
import torch
from run_case import Audit

def main():
    torch.set_num_threads(6);torch.set_default_dtype(torch.float32)
    m=load_module(64);m.get_device=lambda:torch.device('cpu')
    rng=np.random.default_rng(913)
    x=rng.normal(size=(96,2));s=rng.normal(size=(96,2));a=np.eye(2);target=rng.uniform(size=(128,2))
    results=[]
    for rotation in [True,False]:
        cfg=m.TrainConfig(n_samples=96,batch_size=64,num_epochs=4,eval_every=2,seed=11,
            hidden_dim=16,orthogonalize_b=rotation,use_rotation_parameterization=rotation,
            checkpoint_selection='final' if rotation else 'target_mmd_plateau',checkpoint_mmd_max_samples=64)
        audit=Audit(m,64);audit.install()
        try:y,b,h=m.train_codine_bss(x,s,a,cfg,reference_uv_np=target)
        finally:audit.restore()
        y2,b2,h2=m.train_codine_bss(x,s[::-1].copy(),a,cfg,reference_uv_np=target)
        assert np.array_equal(y,y2) and np.array_equal(b,b2) and h['selected_epoch']==h2['selected_epoch']
        assert np.isfinite(h['kl']).all() and y.dtype==np.float64
        torch.manual_seed(cfg.seed)
        original=m.CodineNet(2,16)
        init=hashlib.sha256(b''.join(p.detach().numpy().astype(np.float64).tobytes() for p in original.parameters())).hexdigest()
        assert audit.initial_weights==init
        results.append(dict(rotation=rotation,source_blind_outputs_bitwise=True,source_blind_checkpoint=True,
            original_initial_weights_preserved=True,dtypes=audit.dtypes,counts=audit.counts))
    atomic_json(ROOT/'validation/cpu_checks.json',dict(status='PASS',checks=results,
        note='Adam step is an integer-valued scalar counter stored by PyTorch in float32; parameters, gradients and moment tensors are float64.'))
    print('CPU VALIDATION PASS')

if __name__=='__main__': main()
