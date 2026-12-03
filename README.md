# Invertible Transformer

A PyTorch research prototype for self-attention in normalizing flows. The Gram and directional blocks exchange signed values between tokens and support explicit inversion and exact log-determinants. The image models apply these blocks to MNIST and CIFAR-10 and sample by decoding an ordinary Gaussian latent.

Dense Gram gave the best CIFAR-10 validation likelihood among the three matched models. Its samples were still mostly textured patches, and MNIST samples often had broken strokes. [Results and sample grids](docs/results.md) explain what the experiments established and where the models fell short.

## Run the model

Use Python 3.11 in the `python311` environment. The checkpoints were replayed with PyTorch 2.11 on CPU.

```sh
python -m pip install -e .
python -m invertible_transformer.sample
```

The sample command downloads and verifies the 15,000-update CIFAR-10 Gram checkpoint. It writes 64 uncurated images to `tmp/generative_flow/interface/generated.png` using seed 550702. Choose another checkpoint, device, or seed in [`sample.py`](invertible_transformer/sample.py). The same module supports encoding, decoding, interpolation, and validation likelihood through `MODE`.

To train, set the dataset, model, and update budget at the top of [`train.py`](invertible_transformer/train.py), then run `python -m invertible_transformer.train`. The runner saves weights, validation metrics, sample grids, and a resumable optimizer snapshot. Run `python -m unittest discover -s tests` for the inverse and Jacobian checks.

## Research archive

The [`research-archive`](https://github.com/diegobonilla98/Invertible-Transformer/tree/research-archive) tag preserves the full experiment code, logs, proofs, drafts, and original reproduction instructions. Model weights and sample grids are in the [checkpoint release](https://github.com/diegobonilla98/Invertible-Transformer/releases/tag/generative-checkpoints-v1).
