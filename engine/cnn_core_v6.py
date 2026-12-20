"""Magnitude pruning of only the final visual CNN projection; no global core edits."""
import math
import numpy as np
import torch
import core

TARGET='cnn.7.weight'


def parameter(model):
    layer=model.cnn[7]
    assert type(layer) is torch.nn.Linear
    assert layer.weight.shape==(256,9216) and layer.weight.numel()==2359296
    assert dict(model.named_parameters())[TARGET] is layer.weight
    return layer.weight


def magnitude_masks(model,fraction):
    assert 0<=fraction<1
    weight=parameter(model)
    values=weight.detach().cpu().reshape(-1).abs().numpy()
    order=np.argsort(values,kind='stable')
    mask=np.ones(len(values),dtype=np.bool_)
    mask[order[:math.floor(len(values)*fraction)]]=False
    return {TARGET:torch.from_numpy(mask.copy()).reshape(weight.shape).to(weight.device)}


def sparsity(model,masks):
    assert set(masks)=={TARGET}
    weight=parameter(model);mask=masks[TARGET]
    assert mask.dtype==torch.bool and mask.shape==weight.shape
    total=sum(p.numel() for p in model.parameters());removed=int((~mask).sum())
    return dict(pruning_scope='cnn_final_projection_only',pruned_parameter_names=[TARGET],
                cnn_projection_weights=weight.numel(),masked_cnn_projection_weights=removed,
                cnn_projection_mask_fraction=removed/weight.numel(),all_parameters=total,
                masked_fraction_of_all_parameters=removed/total,
                dense_tensor_shapes_unchanged=True)


def checked_load_model(path=None,device='cpu'):
    model,pack=core.load_model(path,device)
    if path is not None:
        assert pack['course_project']['pruning_scope']=='cnn_final_projection_only'
        masks=pack['pruning_masks']
        assert set(masks)=={TARGET} and masks[TARGET].shape==parameter(model).shape
        assert masks[TARGET].dtype==torch.bool
        core.assert_masked(model,{TARGET:masks[TARGET].to(device)})
    return model,pack
