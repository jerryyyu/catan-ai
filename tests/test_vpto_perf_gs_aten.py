"""Run with the pinned GoodSettler interpreter on Apple Silicon."""
import platform
import unittest
from pathlib import Path

from scripts import vpto_perf_gs_aten as probe


class Guards(unittest.TestCase):
    def test_fixed_operations(self):
        # Invalid arguments must fail even without loading the native code.
        import sys
        from unittest.mock import patch

        with patch.dict(sys.modules, torch=object()):
            with self.assertRaises(ValueError):
                probe._softmax(None, 1)
            with self.assertRaises(ValueError):
                probe._gelu(None, 'tanh')


@unittest.skipUnless(platform.system() == 'Darwin' and platform.machine() == 'arm64', 'Apple Silicon only')
class Native(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
        except ImportError:
            raise unittest.SkipTest('requires GoodSettler torch') from None
        lib = Path(torch.__file__).resolve().parent / 'lib/libtorch_cpu.dylib'
        if not lib.exists() or probe._sha(lib) != probe.TORCH_CPU:
            raise unittest.SkipTest('requires pinned libtorch_cpu')
        cls.torch = torch
        probe._register()

    def test_parity(self):
        torch = self.torch
        gen = torch.Generator().manual_seed(42)
        for scale in (0, 1, 8):
            for name, shape in [('gelu', (1, 78, 768)), ('softmax', (1, 6, 78, 78))]:
                x = torch.randn(shape, generator=gen) * scale
                ref = torch.nn.functional.gelu(x) if name == 'gelu' else torch.softmax(x, -1)
                got = getattr(torch.ops.vpto_gs, name)(x)
                self.assertEqual(got.numpy().tobytes(), ref.numpy().tobytes())

    def test_gelu_across_blocks(self):
        torch = self.torch
        # Cross block and row boundaries with a nonzero storage offset.
        gen = torch.Generator().manual_seed(554)
        x = torch.randn(78 * 768 + 1, generator=gen)[1:].view(1, 78, 768)
        x[0, :, 62:66] = torch.tensor([-0.0, 0.0, 2.0**-12, -(2.0**-12)])
        x[0, -1, -4:] = torch.tensor([5.5, -5.5, 12., -12.])
        before = x.numpy().tobytes()
        expected = torch.nn.functional.gelu(x)
        got = torch.ops.vpto_gs.gelu(x)
        self.assertEqual(got.numpy().tobytes(), expected.numpy().tobytes())
        self.assertEqual(x.numpy().tobytes(), before)

    def test_buffer_guards(self):
        torch = self.torch
        x = torch.empty(1, 6, 78, 78)
        for bad in (x.double(), x[0], x.transpose(2, 3), x[:, :, :-1], x.clone().requires_grad_()):
            with self.assertRaises(ValueError):
                torch.ops.vpto_gs.softmax(bad)
        with self.assertRaises(ValueError):
            torch.ops.vpto_gs.gelu(x)
