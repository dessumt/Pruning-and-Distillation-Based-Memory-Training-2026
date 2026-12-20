"""Physical FFN neurons or CNN projection neurons; unchanged DT-RMT token interface."""
import copy,io
from core import *

def architecture(model):
    return dict(ffn_hidden_sizes=[l.linear1.out_features for l in model.transformer.layers],cnn_projection_width=model.cnn[7].out_features)

def pack_arch(pack):
    if 'compact_arch' in pack:return pack['compact_arch']
    return dict(ffn_hidden_sizes=pack.get('structural_pruning',{}).get('hidden_sizes',[4*pack['cfg']['d_model']]*pack['cfg']['n_layer']),cnn_projection_width=256)

def make_model(cfg,arch=None):
    assert cfg['encoder']=='cnn' and cfg['obs_tokens'] and cfg['dropout']==0
    model=DTRMTSpec(**cfg)
    if arch:
        widths=arch['ffn_hidden_sizes'];k=arch['cnn_projection_width']
        assert len(widths)==cfg['n_layer'] and 0<k<=256
        for layer,w in zip(model.transformer.layers,widths):
            assert 0<w<=4*cfg['d_model']
            if layer.linear1.out_features!=w:
                layer.linear1=torch.nn.Linear(cfg['d_model'],w)
                layer.linear2=torch.nn.Linear(w,cfg['d_model'])
        if k!=256:
            model.cnn[7]=torch.nn.Linear(9216,k)
            model.top=torch.nn.Linear(k,cfg['d_model'])
            model.wrist=torch.nn.Linear(k,cfg['d_model'])
    return model

def load_model(path=None,device='cpu'):
    path=ROOT/'inputs/teacher.pt' if path is None else Path(path)
    if not path.is_absolute():path=ROOT/path
    assert ROOT in path.resolve().parents
    pack=torch.load(path,map_location='cpu',weights_only=False)
    assert pack['lam']==1
    model=make_model(pack['cfg'],pack_arch(pack));model.load_state_dict(pack['state_dict'],strict=True)
    return model.to(device),pack

def choose(scores,percentage):
    keep=len(scores)*(100-percentage)//100
    assert keep>0
    return torch.from_numpy(np.sort(np.argsort(-scores,kind='stable')[:keep]).copy()).long()

def shrink(source,scope,percentage):
    assert scope in ('ffn','cnn') and percentage in (20,25,40,50,60,70,75,80,90)
    assert architecture(source)==dict(ffn_hidden_sizes=[1024]*4,cnn_projection_width=256)
    model=copy.deepcopy(source).cpu();dense=copy.deepcopy(source).cpu();indices=[]
    with torch.no_grad():
        if scope=='ffn':
            for layer,reference in zip(model.transformer.layers,dense.transformer.layers):
                w1,b1,w2,b2=layer.linear1.weight,layer.linear1.bias,layer.linear2.weight,layer.linear2.bias
                score=((w1.double().square().sum(1)+b1.double().square()).sqrt()*w2.double().square().sum(0).sqrt()).numpy()
                ix=choose(score,percentage);indices.append(ix.tolist())
                a=torch.nn.Linear(w1.shape[1],len(ix));b=torch.nn.Linear(len(ix),w2.shape[0])
                a.weight.copy_(w1[ix]);a.bias.copy_(b1[ix]);b.weight.copy_(w2[:,ix]);b.bias.copy_(b2)
                layer.linear1,layer.linear2=a,b
                removed=torch.ones(len(score),dtype=torch.bool);removed[ix]=False
                reference.linear1.weight[removed]=0;reference.linear1.bias[removed]=0;reference.linear2.weight[:,removed]=0
        else:
            layer=model.cnn[7];top=model.top;wrist=model.wrist
            incoming=(layer.weight.double().square().sum(1)+layer.bias.double().square()).sqrt()
            outgoing=(top.weight.double().square().sum(0)+wrist.weight.double().square().sum(0)).sqrt()
            ix=choose((incoming*outgoing).numpy(),percentage);indices.append(ix.tolist())
            a=torch.nn.Linear(9216,len(ix));t=torch.nn.Linear(len(ix),256);w=torch.nn.Linear(len(ix),256)
            a.weight.copy_(layer.weight[ix]);a.bias.copy_(layer.bias[ix])
            t.weight.copy_(top.weight[:,ix]);t.bias.copy_(top.bias)
            w.weight.copy_(wrist.weight[:,ix]);w.bias.copy_(wrist.bias)
            model.cnn[7],model.top,model.wrist=a,t,w
            removed=torch.ones(256,dtype=torch.bool);removed[ix]=False
            dense.cnn[7].weight[removed]=0;dense.cnn[7].bias[removed]=0
            dense.top.weight[:,removed]=0;dense.wrist.weight[:,removed]=0
    spec=dict(scope=scope,nominal_percentage=percentage,kept_indices=indices,
        ranking='L2 incoming including bias times combined L2 outgoing; stable ties; preserve neuron order',
        removed=('FFN linear1 rows/bias and linear2 columns' if scope=='ffn' else 'cnn.7 rows/bias and matching top.weight/wrist.weight columns'),
        unit=('FFN hidden neurons per layer' if scope=='ffn' else 'CNN projection output neurons shared by both cameras'))
    return model,dense,spec

def summary(model,masks=None):
    arch=architecture(model);ffn=arch['ffn_hidden_sizes'];cnn=arch['cnn_projection_width']
    scope='ffn' if any(w!=1024 for w in ffn) else 'cnn' if cnn!=256 else 'baseline'
    assert not (any(w!=1024 for w in ffn) and cnn!=256),'Independent component experiments only'
    actual=1-sum(ffn)/(4*1024) if scope=='ffn' else 1-cnn/256 if scope=='cnn' else 0.
    return dict(pruning_scope='structural_'+scope,compact_arch=arch,actual_removed_fraction=actual,
        dense_tensor_shapes_unchanged=scope=='baseline',all_unmasked_student_parameters_trainable=True,
        token_width=model.d_model,memory_tokens=model.n_mem)

def minimal_export(model):
    payload=dict(cfg=dict(model.cfg),compact_arch=architecture(model),state_dict={k:v.detach().cpu().clone() for k,v in model.state_dict().items()})
    b=io.BytesIO();torch.save(payload,b);raw=b.getvalue()
    restored=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=False)
    m=make_model(restored['cfg'],restored['compact_arch']);m.load_state_dict(restored['state_dict'],strict=True)
    assert state_hash(m)==state_hash(model)
    return raw

def prepare():
    torch.set_num_threads(1);check_inputs()
    out=new_dir('prepared/grid');original,pack=load_model();original.eval();before=state_hash(original)
    data=Path(config()['data_root'])/'npy'
    rgb=np.load(data/'rgb.npy',mmap_mode='r');props=np.load(data/'proprio.npy',mmap_mode='r');lengths=np.load(data/'length.npy',mmap_mode='r')
    rows=[]
    for scope,levels in [('ffn',(20,40,60,70,80,90)),('cnn',(70,80,90))]:
        for level in levels:
            model,dense,spec=shrink(original,scope,level);model.eval();dense.eval();ae=me=0.
            with torch.no_grad():
                for episode in range(8):
                    mem=model.init_memory(1);dm=dense.init_memory(1)
                    for step in range(int(lengths[episode])):
                        x=torch.from_numpy(np.array(rgb[episode,step:step+1],copy=True));p=torch.from_numpy(np.array(props[episode,step:step+1],dtype=np.float32,copy=True))
                        a,mem=model(x,p,mem);da,dm=dense(x,p,dm)
                        ae=max(ae,float((a-da).abs().max()));me=max(me,float((mem-dm).abs().max()))
                assert math.isfinite(ae) and math.isfinite(me)
            # FP32 matrix shapes can introduce small rounding differences which
            # accumulate through recurrent memory. Verify the removal algebra in
            # FP64 while keeping shared RGB preprocessing identical in FP32.
            precise=copy.deepcopy(model).double();reference=copy.deepcopy(dense).double()
            hooks=[m.cnn.register_forward_pre_hook(lambda module,args:(args[0].double(),)) for m in (precise,reference)]
            ae64=me64=0.
            try:
                with torch.no_grad():
                    for episode in range(8):
                        mem=precise.init_memory(1);dm=reference.init_memory(1)
                        for step in range(int(lengths[episode])):
                            x=torch.from_numpy(np.array(rgb[episode,step:step+1],copy=True))
                            p=torch.from_numpy(np.array(props[episode,step:step+1],dtype=np.float64,copy=True))
                            a,mem=precise(x,p,mem);da,dm=reference(x,p,dm)
                            ae64=max(ae64,float((a-da).abs().max()));me64=max(me64,float((mem-dm).abs().max()))
                    assert ae64<1e-8 and me64<1e-8,(scope,level,ae64,me64)
            finally:
                for hook in hooks:hook.remove()
                del precise,reference
            key=f'structural_{scope}{level}';folder=new_dir(out/key)
            meta=dict(variant=key,optimizer_updates=0,nominal_percentage=level,teacher_sha256=sha(ROOT/'inputs/teacher.pt'),
                compact_dense_equivalence=dict(fp32_max_action_error=ae,fp32_max_memory_error=me,fp64_max_action_error=ae64,fp64_max_memory_error=me64,fp64_threshold=1e-8,episodes=8,rgb_preprocessing_shared_fp32=True),**summary(model))
            source=dict(pack,compact_arch=architecture(model),compact_pruning=spec)
            save_pack(folder/'model.pt',model,source,{},meta)
            loaded,_=load_model(folder/'model.pt');assert state_hash(loaded)==state_hash(model)
            exported=minimal_export(model)
            with (folder/'deployment.pt').open('xb') as f:f.write(exported)
            row=dict(**meta,checkpoint=str((folder/'model.pt').relative_to(ROOT)),checkpoint_sha256=sha(folder/'model.pt'),deployment_bytes=len(exported))
            rows.append(row);print(json.dumps(row),flush=True)
    assert before==state_hash(original)
    write_json(out/'manifest.json',dict(complete=True,variants=rows,inputs=check_inputs()))

if __name__=='__main__':prepare()
