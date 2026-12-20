"""Small numerical checks; synthetic inputs, no trained weights or simulator."""
import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'engine'))
import core as C
import compact as K
import cnn_core_v6 as CNN

CFG = dict(d_model=256, n_mem=5, n_layer=4, n_head=4, dropout=0,
           vis_proj=256, prop_emb=64, obs_tokens=True, siglip_head=False,
           encoder='cnn', aug_shift=0, aug='oft')

class PruningTests(unittest.TestCase):
    def setUp(self):
        C.torch.set_num_threads(1)
        C.torch.manual_seed(7)
        self.teacher = C.DTRMTSpec(**CFG).eval()

    def test_ffn_masks_survive_adam(self):
        model = copy.deepcopy(self.teacher)
        masks = C.magnitude_masks(model, .4)
        eligible = sum(p.numel() for p in C.ffn_parameters(model).values())
        self.assertEqual(sum(int((~m).sum()) for m in masks.values()), int(eligible*.4))
        before_cnn = model.cnn[7].weight.detach().clone()
        C.apply_masks(model, masks)
        opt = C.torch.optim.Adam(C.ffn_parameters(model).values(), lr=1e-4)
        sum(p.sum() for p in C.ffn_parameters(model).values()).backward()
        C.mask_gradients(model, masks)
        opt.step()
        C.apply_masks(model, masks, opt)
        C.assert_masked(model, masks)
        self.assertTrue(C.torch.equal(model.cnn[7].weight, before_cnn))
        for name, parameter in C.ffn_parameters(model).items():
            for value in opt.state[parameter].values():
                if C.torch.is_tensor(value) and value.shape == parameter.shape:
                    self.assertEqual(int(C.torch.count_nonzero(value[~masks[name]])), 0)

    def test_cnn_mask_targets_only_projection(self):
        masks = CNN.magnitude_masks(self.teacher, .9)
        self.assertEqual(set(masks), {'cnn.7.weight'})
        self.assertEqual(int((~masks['cnn.7.weight']).sum()), int(256*9216*.9))

    def test_structural_equivalence(self):
        for scope, level, width in [('ffn', 40, 614), ('cnn', 70, 76), ('ffn', 25, 768)]:
            with self.subTest(scope=scope, level=level):
                before = C.state_hash(self.teacher)
                model, dense, _ = K.shrink(self.teacher, scope, level)
                self.assertEqual(K.architecture(model)['ffn_hidden_sizes'][0] if scope == 'ffn'
                                 else K.architecture(model)['cnn_projection_width'], width)
                model.double().eval(); dense.double().eval()
                hooks = [m.cnn.register_forward_pre_hook(lambda module, args: (args[0].double(),))
                         for m in (model, dense)]
                try:
                    with C.torch.no_grad():
                        mm, dm = model.init_memory(1), dense.init_memory(1)
                        for _ in range(2):
                            x = C.torch.randint(0, 256, (1, 128, 128, 6), dtype=C.torch.uint8)
                            p = C.torch.randn(1, 7, dtype=C.torch.float64)
                            a, mm = model(x, p, mm)
                            b, dm = dense(x, p, dm)
                            self.assertLess(float((a-b).abs().max()), 1e-8)
                            self.assertLess(float((mm-dm).abs().max()), 1e-8)
                finally:
                    for hook in hooks:
                        hook.remove()
                self.assertEqual(C.state_hash(self.teacher), before)

    def test_kd_frozen_teacher_and_shared_augmentation(self):
        teacher = C.freeze_teacher(self.teacher)
        student = copy.deepcopy(teacher).requires_grad_(True).train()
        f = C.torch.randint(0, 256, (2, 2, 128, 128, 6), dtype=C.torch.uint8)
        p, a = C.torch.randn(2, 2, 7), C.torch.randn(2, 2, 7)
        n = C.torch.tensor([2, 2])
        before = C.state_hash(teacher)
        loss, stats, memory, teacher_memory = C.recovery_step(
            student, teacher, f, p, a, n, student.init_memory(2),
            teacher.init_memory(2).detach().clone(), 0, [[1], [1]], 1.0)
        self.assertLess(abs(stats['kd_mean']), 1e-12)
        loss.backward()
        self.assertTrue(all(v.grad is None for v in teacher.parameters()))
        self.assertTrue(any(v.grad is not None for v in student.parameters()))
        self.assertFalse(memory.requires_grad)
        self.assertFalse(teacher_memory.requires_grad)
        self.assertEqual(C.state_hash(teacher), before)

    def test_compact_export_roundtrip(self):
        model, _, _ = K.shrink(self.teacher, 'ffn', 80)
        model.eval()
        raw = K.minimal_export(model)
        self.assertLess(len(raw), len(K.minimal_export(self.teacher)))

if __name__ == '__main__':
    unittest.main()
