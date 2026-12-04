from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[1]))
from repo_bootstrap import REPO_ROOT

import argparse
import ctypes as ct
from ctypes import wintypes as wt
from dataclasses import asdict
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import threading
import time

ROOT = REPO_ROOT
sys.path.insert(0, str(ROOT))
OUT = ROOT / 'artifacts/metrics/revision_20260917/table7_resources'


class PdhGpu:
    class Value(ct.Structure):
        _fields_ = [('status', wt.DWORD), ('value', ct.c_longlong)]
    class Item(ct.Structure):
        pass

    def __init__(self):
        self.pid = os.getpid()
        if not hasattr(self.Item, '_fields_'):
            self.Item._fields_ = [('name', wt.LPWSTR), ('data', self.Value)]
        self.dll = ct.WinDLL('pdh')
        self.query = wt.HANDLE()
        self.dll.PdhOpenQueryW.argtypes = [wt.LPCWSTR, ct.c_size_t, ct.POINTER(wt.HANDLE)]
        self.dll.PdhAddEnglishCounterW.argtypes = [wt.HANDLE, wt.LPCWSTR, ct.c_size_t, ct.POINTER(wt.HANDLE)]
        self.dll.PdhCollectQueryData.argtypes = [wt.HANDLE]
        self.dll.PdhGetFormattedCounterArrayW.argtypes = [wt.HANDLE, wt.DWORD, ct.POINTER(wt.DWORD), ct.POINTER(wt.DWORD), ct.c_void_p]
        self.dll.PdhCloseQuery.argtypes = [wt.HANDLE]
        self.check(self.dll.PdhOpenQueryW(None, 0, ct.byref(self.query)))
        self.counters = {}
        for name in ('Dedicated Usage', 'Shared Usage'):
            handle = wt.HANDLE()
            self.check(self.dll.PdhAddEnglishCounterW(self.query, '\\GPU Process Memory(*)\\'+name, 0, ct.byref(handle)))
            self.counters[name] = handle

    @staticmethod
    def check(status):
        if status:
            raise OSError(f'PDH status {status & 0xffffffff:#x}')

    def sample(self):
        self.check(self.dll.PdhCollectQueryData(self.query))
        result = {}
        for name, handle in self.counters.items():
            size, count = wt.DWORD(), wt.DWORD()
            status = self.dll.PdhGetFormattedCounterArrayW(handle, 0x400, ct.byref(size), ct.byref(count), None)
            if (status & 0xffffffff) != 0x800007d2:
                self.check(status)
            buf = ct.create_string_buffer(size.value)
            self.check(self.dll.PdhGetFormattedCounterArrayW(handle, 0x400, ct.byref(size), ct.byref(count), buf))
            items = ct.cast(buf, ct.POINTER(self.Item))
            matches = [items[i].data.value for i in range(count.value)
                       if items[i].name.startswith(f'pid_{self.pid}_') and items[i].data.status in (0,1)]
            result[name] = sum(matches) if matches else None
        return result

    def close(self):
        self.dll.PdhCloseQuery(self.query)


class Monitor:
    def __init__(self):
        import psutil
        self.process = psutil.Process()
        self.stop_event = threading.Event()
        self.samples = []
        self.errors = []
        self.pdh = PdhGpu()

    def sample(self):
        record = dict(t=time.perf_counter(), rss=self.process.memory_info().rss)
        try:
            record.update(self.pdh.sample())
        except OSError as exc:
            self.errors.append(str(exc))
        self.samples.append(record)

    def loop(self):
        while not self.stop_event.wait(.1):
            self.sample()

    def start(self):
        self.sample()
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join()
        self.sample()
        self.pdh.close()
        return {key: max((s[key] for s in self.samples if s.get(key) is not None), default=None)
                for key in ('rss','Dedicated Usage','Shared Usage')}


def worker(method, n, seed, compact=False):
    import numpy as np
    import pandas as pd
    import psutil
    import torch
    import scipy
    import sklearn
    import copula_codine_bss_demo as demo
    import codine_experiment_utils as cu
    import methodes.keziou_method as km
    from audit_metrics.recalculate_article_tables import scenario
    from experience_6.run_exp6_multi_copula import _keziou_internal_effective_mixing
    from bss_metrics import evaluate_sources
    label = 'Copula-CODINE BSS' if method == 'codine' else 'Keziou 2014 (FGM theta>0)'
    frame = pd.read_csv(ROOT / 'artifacts/metrics/revision_20260917/experience_3/outputs/exp3_scalability_runs.csv')
    row = frame[(frame.Method == label) & (frame.N_samples == n) & (frame.seed == seed)].iloc[0].to_dict()
    config = json.loads(row['meta.replay_config_json'])
    s, x, a, _ = scenario(3, row)
    if compact:
        assert method == 'keziou'
        import math

        def compact_k(u):
            v = u.mul(-.5)
            v.mul_(u)
            v.exp_()
            v.mul_(1.0/math.sqrt(2.0*math.pi))
            return v
        def compact_K(u):
            v = u.div(math.sqrt(2.0))
            v.erf_()
            v.add_(1.0)
            v.mul_(.5)
            return v
        def compact_grad_copula(U_hat, H, dF):
            n_samples, n_src = U_hat.shape
            diff = U_hat.unsqueeze(0)-U_hat.unsqueeze(1)
            k_all = compact_k(diff/H.reshape(1,1,-1))
            prod_k_all = torch.prod(k_all,dim=2)
            dc = torch.zeros((n_samples,n_src,n_src),dtype=U_hat.dtype,device=U_hat.device)
            normalising = float(n_samples)*torch.prod(H)
            for i in range(n_src):
                k_i = k_all[:,:,i]
                denom = torch.clamp(k_i,min=1e-300)
                prod_except_i = torch.where(k_i>1e-300,prod_k_all/denom,torch.zeros_like(prod_k_all))
                kp_i = km._k_prime_t(diff[:,:,i]/H[i])/H[i]
                factor = prod_except_i*kp_i

                del k_i,denom,prod_except_i,kp_i
                for j in range(n_src):
                    dF_diff = dF[:,i,j].unsqueeze(0)-dF[:,i,j].unsqueeze(1)
                    dc[:,i,j] = torch.sum(factor*dF_diff,dim=1)/normalising
                    del dF_diff
                del factor
            return dc
        km._k_t, km._K_t, km._grad_copula_t = compact_k, compact_K, compact_grad_copula

    warm = torch.ones((32,32), device='cuda')
    warm = warm @ warm
    torch.cuda.synchronize()
    del warm
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    monitor = Monitor()
    monitor.start()
    counts = dict(critic_updates=0, separator_updates=0, source_draws=0, target_draws=0,
                  checkpoints=0, marginal_cdf_calls=0, density_calls=0, gradient_calls=0)
    original_sample = demo.sample_batch
    original_step = torch.optim.Adam.step
    original_evaluate = demo.evaluate_demixing
    batch_calls = 0
    if method == 'codine':
        def sample_batch(tensor, batch_size):
            nonlocal batch_calls
            idx_in_epoch = batch_calls % 7
            category = 'target_draws' if idx_in_epoch in (1,3,5) else 'source_draws'
            counts[category] += min(batch_size, tensor.shape[0])
            batch_calls += 1
            return original_sample(tensor, batch_size)
        def step(optimizer, *args, **kwargs):
            params = optimizer.param_groups[0]['params']
            name = 'separator_updates' if len(params) == 1 else 'critic_updates'
            counts[name] += 1
            return original_step(optimizer, *args, **kwargs)
        def checkpoint(*args, **kwargs):
            counts['checkpoints'] += 1
            return original_evaluate(*args, **kwargs)
        demo.sample_batch = sample_batch
        torch.optim.Adam.step = step
        demo.evaluate_demixing = checkpoint
    else:
        for func, field in (('_marginal_cdf_t','marginal_cdf_calls'),
                            ('_copula_density_t','density_calls'), ('_gradient_klm_t','gradient_calls')):
            original = getattr(km, func)
            def counted(*args, _fn=original, _field=field, **kwargs):
                counts[_field] += 1
                return _fn(*args, **kwargs)
            setattr(km, func, counted)
    torch.cuda.synchronize()
    baseline = dict(allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved(),
                    driver_free=torch.cuda.mem_get_info()[0])
    start = time.perf_counter()
    if method == 'codine':
        cfg = demo.TrainConfig(**config)
        xw, whitening = cu.pca_whiten(x)
        aw = whitening @ a
        uv, target_meta = cu.sample_target_copula(size=int(row['meta.target_reference_size']),
            n_src=2, family='fgm', param=.9, seed=100000+seed)
        y, b, history = cu.train_codine_bss(xw, s, aw, cfg, reference_uv_np=uv)
        g = b @ aw
        core = history['elapsed_sec']
        selected_epoch = history['selected_epoch']
    else:
        raw = km.run_keziou(x, **config)
        y, b = raw['Y'], raw['W']
        core = raw['elapsed']
        selected_epoch = 30
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-start
    peaks = dict(allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())
    monitor_peaks = monitor.stop()
    if method == 'keziou':
        g = b @ _keziou_internal_effective_mixing(x, a)
        counts['separator_updates'] = counts['gradient_calls']
        counts['source_draws'] = counts['separator_updates']*n
    metrics = evaluate_sources(y, s)
    differences = {key:float(metrics[value]-row[key]) for key,value in
                   (('MSE','mean_mse'),('|r|','mean_abs_corr'),('SNR(dB)','mean_snr_db'))}
    from audit_metrics.audit_table6_amari import amari
    differences['Amari'] = amari(g)-row['Amari']
    assert max(abs(v) for v in differences.values()) < 1e-8, differences
    with np.load(ROOT / row['meta.evaluation_artifact']) as archived:
        output_max_difference = float(np.max(np.abs(y-archived['Y'])))
    assert output_max_difference < 1e-8, output_max_difference
    if method == 'codine':
        assert counts['critic_updates'] == 2400 and counts['separator_updates'] == 800
        assert counts['source_draws'] == 3200*min(n,1024)
        assert counts['target_draws'] == 2400*min(n,1024)
        assert counts['checkpoints'] == 8
    else:
        assert counts['gradient_calls'] == 30 and counts['marginal_cdf_calls'] == 60
    prop = torch.cuda.get_device_properties(0)
    result = dict(method=method,variant='compact_kernels' if compact else 'original',n=n,seed=seed,status='ok',total_seconds=elapsed,core_seconds=core,
        counts=counts, selected_epoch=selected_epoch, cuda_baseline=baseline, cuda_peak=peaks,
        sampled_peaks=monitor_peaks, monitor_errors=monitor.errors, sample_count=len(monitor.samples),
        config=config, metric_differences=differences, output_max_difference=output_max_difference,
        archived_table_total_seconds=row['time_total(s)'], archived_table_core_seconds=row['time_core(s)'],
        environment=dict(platform=platform.platform(), python=platform.python_version(),
            torch=torch.__version__,cuda_runtime=torch.version.cuda,numpy=np.__version__,scipy=scipy.__version__,
            sklearn=sklearn.__version__,gpu=prop.name,gpu_bytes=prop.total_memory,
            ram_bytes=psutil.virtual_memory().total,torch_cpu_threads=torch.get_num_threads(),
            cpu_logical=psutil.cpu_count(),cpu_physical=psutil.cpu_count(logical=False),
            allow_tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
            float32_matmul_precision=torch.get_float32_matmul_precision()),
        implementation_sha256={str(p):hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in
            ('copula_codine_bss_demo.py','codine_experiment_utils.py','comparators/methodes/keziou_method.py')})
    prefix = method + ('_compact' if compact else '')
    dest = OUT / f'{prefix}_n{n}_seed{seed}.json'
    dest.write_text(json.dumps(result,indent=2),encoding='utf-8')
    (OUT / f'{prefix}_n{n}_seed{seed}_samples.json').write_text(json.dumps(monitor.samples),encoding='utf-8')
    print(json.dumps({k:result[k] for k in ('method','n','seed','total_seconds','cuda_peak','sampled_peaks','monitor_errors')}),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--worker',choices=['codine','keziou'])
    parser.add_argument('--n',type=int,default=1000)
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--all',action='store_true')
    parser.add_argument('--compact-kernels',action='store_true')
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.worker:
        worker(args.worker,args.n,args.seed,args.compact_kernels)
    elif args.all:
        for seed in range(5):
            for n in (1000,2000,5000,7000):

                for method in (('codine','keziou') if seed%2==0 else ('keziou','codine')):
                    dest=OUT/f'{method}_n{n}_seed{seed}.json'
                    if dest.exists():
                        continue
                    print(f'START {method} N={n} seed={seed}',flush=True)
                    with (OUT/f'{method}_n{n}_seed{seed}.log').open('w',encoding='utf-8') as log:
                        subprocess.run([sys.executable,__file__,'--worker',method,'--n',str(n),'--seed',str(seed)],
                            cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
                    result=json.loads(dest.read_text())
                    print(f'DONE {method} N={n} seed={seed}: {result["total_seconds"]:.3f}s; '
                          f'CUDA peak {result["cuda_peak"]["allocated"]/2**30:.3f} GiB; '
                          f'shared {result["sampled_peaks"]["Shared Usage"]}',flush=True)


if __name__=='__main__':
    main()
