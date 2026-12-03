import unittest

import torch

from invertible_transformer import ImageGenerator, ModelConfig
from invertible_transformer.model import AttentionBlock


class FlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_attention_inverse_and_ambient_logdet(self):
        torch.manual_seed(612)
        position = torch.randn(1, 4, 4, dtype=torch.float64)
        x = torch.randn(1, 4, 12, dtype=torch.float64)
        y = torch.randn_like(x)
        for kind in ("gram", "directional"):
            with self.subTest(kind=kind):
                block = AttentionBlock(12, 3, 3, kind, radix=4).double()
                encoded, logdet = block(x, position, False)
                decoded, inverse_logdet = block(encoded, position, True)
                inverse, inverse_y_logdet = block(y, position, True)
                recovered, y_logdet = block(inverse, position, False)
                jacobian = torch.autograd.functional.jacobian(
                    lambda v: block(v.reshape_as(x), position, False)[0].flatten(),
                    x.flatten(),
                    vectorize=True,
                )
                expected = torch.linalg.slogdet(jacobian).logabsdet
                torch.testing.assert_close(decoded, x, rtol=0, atol=1e-10)
                torch.testing.assert_close(recovered, y, rtol=0, atol=1e-10)
                torch.testing.assert_close(inverse_logdet, -logdet, rtol=0, atol=1e-10)
                torch.testing.assert_close(inverse_y_logdet, -y_logdet, rtol=0, atol=1e-10)
                torch.testing.assert_close(logdet.squeeze(), expected, rtol=0, atol=1e-10)

    def test_image_round_trip(self):
        torch.manual_seed(612)
        model = ImageGenerator(ModelConfig("cifar", "gram", 3, 612, preprocessing="logit_dct")).double()
        pixels = 64 + 128 * torch.rand(2, 3, 32, 32, dtype=torch.float64)
        with torch.no_grad():
            latents, logdet = model.encode(pixels)
            decoded, inverse_logdet = model.decode(latents)
        torch.testing.assert_close(decoded, pixels, rtol=0, atol=1e-3)
        torch.testing.assert_close(inverse_logdet, -logdet, rtol=0, atol=1e-3)


if __name__ == "__main__":
    unittest.main()
