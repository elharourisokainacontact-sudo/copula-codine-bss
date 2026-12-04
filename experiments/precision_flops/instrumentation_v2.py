
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from repo_bootstrap import REPO_ROOT

from common import *
import ast, inspect, functools, contextlib, collections, math, time
import torch

COMPONENT_STACK=[]
PROFILE_SCOPES=False

@contextlib.contextmanager
def scope(label):
    COMPONENT_STACK.append(label)
    try:
        if PROFILE_SCOPES:
            with torch.profiler.record_function('A7::'+label): yield
        else: yield
    finally: COMPONENT_STACK.pop()

def instrument(fn, default, folder, ccca=False):
    src=inspect.getsource(fn); tree=ast.parse(src)
    def classify(node):
        t=ast.unparse(node)
        lhs=ast.unparse(node.targets[0]) if isinstance(node,ast.Assign) else ast.unparse(node.target) if isinstance(node,ast.AugAssign) else ''
        if not ccca:
            if lhs in ('diff','diff_yi','diff_xj','dF_diff'): return 'pairwise_differences'
            return default
        if lhs=='delta': return 'pairwise_differences'
        if lhs=='y': return 'separation'
        if lhs in ('h','H'): return 'bandwidths'
        if lhs.startswith('u['): return 'marginal_smoothing'
        if lhs.startswith('sums['): return 'copula_density'
        if lhs in ('square','kernel'):
            return 'marginal_smoothing' if 'math.sqrt' in t else 'copula_density'
        if lhs in ('ut','target') or 'target_score' in lhs or 'target' in t: return 'target_density_score'
        if lhs=='value': return 'copula_density'
        if isinstance(node,ast.Return): return 'gradient_contractions'
        return 'gradient_contractions'
    class Annotate(ast.NodeTransformer):
        def wrap(self,node):
            label=classify(node)
            return ast.copy_location(ast.With(items=[ast.withitem(context_expr=ast.Call(func=ast.Name(id='__A7_scope__',ctx=ast.Load()),args=[ast.Constant(label)],keywords=[]))],body=[node]),node)
        def visit_Assign(self,node): return self.wrap(node)
        def visit_AugAssign(self,node): return self.wrap(node)
        def visit_Return(self,node): return self.wrap(node)
    tree=Annotate().visit(tree)
    definition=tree.body[0]
    definition.body=[ast.With(items=[ast.withitem(context_expr=ast.Call(func=ast.Name(id='__A7_scope__',ctx=ast.Load()),args=[ast.Constant(default)],keywords=[]))],body=definition.body)]
    ast.fix_missing_locations(tree)
    code=ast.unparse(tree)+'\n'
    path=folder/(fn.__name__+'.py')
    with output_path(path).open('x',encoding='utf-8') as f: f.write(code)
    ns=fn.__globals__; ns['__A7_scope__']=scope

    exec(compile(tree,str(path),'exec'),ns)
    return ns[fn.__name__]

class Collector:
    def __init__(self,folder,flops):
        self.folder=folder; self.flops=flops; self.prof=None; self.outer=None; self.steps=0
        self.op=collections.defaultdict(lambda:dict(calls=0,flops=0,self_device_time_us=0.,device_time_us=0.,self_cpu_time_us=0.,cpu_time_us=0.))
        self.shapes=collections.defaultdict(lambda:dict(calls=0,flops=0))
        self.components=collections.Counter(); self.trans=collections.defaultdict(lambda:dict(calls=0,elements=0,flops=0))
        self.chunks=[]; self.backend=None; self.categories=collections.Counter(); self.processing_s=0.
    def start(self):
        self.prof=torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],record_shapes=True,with_flops=self.flops,profile_memory=False,with_stack=False)
        self.prof.start(); self.backend=str(self.prof.profiler.profiler_kind)
    def before_step(self):
        if self.outer is not None: self.outer.__exit__(None,None,None); self.outer=None
        if self.steps and self.steps%10==0: self.flush(); self.start()
        self.steps+=1
        self.outer=torch.profiler.record_function(f'A7::update_{self.steps:04d}'); self.outer.__enter__()
    def flush(self):
        self.prof.stop(); tick=time.perf_counter()
        path=self.folder/f'trace_{len(self.chunks)+1:03d}.json'
        if path.exists(): raise FileExistsError(path)
        self.prof.export_chrome_trace(str(path))
        chunk_flops=0; steps=[]; events=self.prof.events()
        for e in events:
            if e.name.startswith('A7::update_'): steps.append(int(e.name.rsplit('_',1)[1]))
            if not e.name.startswith('aten::'): continue
            flops=int(e.flops or 0); chunk_flops+=flops
            row=self.op[e.name]; row['calls']+=1; row['flops']+=flops
            row['self_device_time_us']+=e.self_device_time_total; row['device_time_us']+=e.device_time_total
            row['self_cpu_time_us']+=e.self_cpu_time_total; row['cpu_time_us']+=e.cpu_time_total
            parent=e.cpu_parent; label='separator_update'
            while parent is not None:
                if parent.name.startswith('A7::') and not parent.name.startswith('A7::update_'):
                    label=parent.name[4:]; break
                parent=parent.cpu_parent
            self.components[label]+=flops
            key=json.dumps([label,e.name,e.input_shapes],separators=(',',':'))
            self.shapes[key]['calls']+=1; self.shapes[key]['flops']+=flops
            if e.name in ('aten::erf','aten::erfc','aten::exp','aten::expm1','aten::log','aten::log1p','aten::sqrt','aten::rsqrt','aten::special_ndtr'):
                t=self.trans[e.name]; t['calls']+=1; t['elements']+=math.prod(e.input_shapes[0]) if e.input_shapes else 0; t['flops']+=flops
        trace=json.loads(path.read_text(encoding='utf-8'))
        for e in trace.get('traceEvents',[]): self.categories[e.get('cat','')]+=1
        elapsed=time.perf_counter()-tick; self.processing_s+=elapsed
        row=dict(chunk=len(self.chunks)+1,path=str(path.relative_to(HERE)),updates=steps,event_count=len(events),flops=chunk_flops,export_and_aggregation_s=elapsed,bytes=path.stat().st_size)
        self.chunks.append(row); save_json(self.folder/f'chunk_{len(self.chunks):03d}.json',row)
        print('PROFILE CHUNK',len(self.chunks),'updates',steps[0] if steps else None,steps[-1] if steps else None,'FLOPs',chunk_flops,flush=True)
        self.prof=None
    def finish(self):
        if self.outer is not None: self.outer.__exit__(None,None,None); self.outer=None
        if self.prof is not None: self.flush()
    def result(self):
        covered=[i for c in self.chunks for i in c['updates']]
        assert covered==list(range(1,self.steps+1))
        total=sum(v['flops'] for v in self.op.values())
        assert total==sum(self.components.values())==sum(c['flops'] for c in self.chunks)
        shaped=[dict(component=json.loads(k)[0],name=json.loads(k)[1],shapes=json.loads(k)[2],**v) for k,v in self.shapes.items()]
        save_csv(self.folder/'operators.csv',[dict(operator=k,**v) for k,v in self.op.items()])
        save_csv(self.folder/'operators_by_shape.csv',shaped)
        return dict(profiler_kind=self.backend,with_flops=self.flops,record_shapes=True,profile_memory=False,with_stack=False,
            requested_activities=['CPU','CUDA'],supported_activities=[str(v) for v in torch.profiler.supported_activities()],
            full_coverage_verified=True,updates=self.steps,total_flops=total,flops_per_update=total/self.steps,
            operators=dict(self.op),operators_by_shape=shaped,components=dict(self.components),transcendental_tensor_calls=dict(self.trans),
            chunks=self.chunks,trace_categories=dict(self.categories),kernel_statistics_available=bool(self.categories['kernel']),
            trace_export_and_aggregation_s=self.processing_s)

def install(method,folder,before_step=lambda:None,profile=False):
    global PROFILE_SCOPES
    PROFILE_SCOPES=profile
    folder.mkdir(parents=True,exist_ok=False)
    if method=='ccca':
        import ccca_precision as CP
        annotated=instrument(CP.loss_gradient,'gradient_contractions',folder,ccca=True)
        def call(*a,**kw): before_step(); return annotated(*a,**kw)
        CP.loss_gradient=call
    else:
        import methodes.keziou_method as K
        labels={'_centreduit_t':'initial_preprocessing','_bandwidth_marginal_t':'bandwidths','_bandwidth_copula_t':'bandwidths',
            '_marginal_cdf_t':'marginal_smoothing','_copula_density_t':'copula_density','_dFhat_dB_t':'gradient_contractions',
            '_grad_copula_t':'gradient_contractions','_fgm_reference_density_t':'target_density_score',
            '_grad_reference_copula_fgm_t':'target_density_score','_gradient_klm_t':'gradient_contractions'}
        for name,label in labels.items(): setattr(K,name,instrument(getattr(K,name),label,folder))
        original=K._bandwidth_marginal_t
        def call(*a,**kw): before_step(); return original(*a,**kw)
        K._bandwidth_marginal_t=call
