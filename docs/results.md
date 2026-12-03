# Image generation results

## CIFAR-10

At 15,000 matched optimizer updates, validation likelihood was **4.74231 bits per dimension** for dense Gram, **4.74970** for directional attention, and **4.80002** for attention coupling. These are development results on the same 1,024 held-out training images with a common dequantization draw. [Paired likelihood records](results/cifar_validation.json)

- Gram. [Weights](https://github.com/diegobonilla98/Invertible-Transformer/releases/download/generative-checkpoints-v1/cifar-gram-dense-15000.pt) · [Uncurated grid](https://github.com/diegobonilla98/Invertible-Transformer/releases/download/generative-checkpoints-v1/cifar-gram-dense-15000-gaussian-grid.png)
- Directional. [Weights](https://github.com/diegobonilla98/Invertible-Transformer/releases/download/generative-checkpoints-v1/cifar-directional-dense-15000.pt) · [Uncurated grid](https://github.com/diegobonilla98/Invertible-Transformer/releases/download/generative-checkpoints-v1/cifar-directional-dense-15000-gaussian-grid.png)
- Coupling. [Weights](https://github.com/diegobonilla98/Invertible-Transformer/releases/download/generative-checkpoints-v1/cifar-attention-coupling-15000.pt) · [Uncurated grid](https://github.com/diegobonilla98/Invertible-Transformer/releases/download/generative-checkpoints-v1/cifar-attention-coupling-15000-gaussian-grid.png)

At 10,000 updates, FID was 193.87, 196.94, and 239.94 respectively, using 50,000 Gaussian samples per model and the same 50,000 CIFAR-10 training reference images. Samples from all three remained texture-dominated. A later matched energy-scaling experiment improved validation likelihood by 0.086 bpd and worsened FID from 193.06 to 202.45. [FID and KID records](results/cifar_sample_metrics.json) · [Energy-scaling analysis](https://github.com/diegobonilla98/Invertible-Transformer/blob/research-archive/research/generative_flow/coherence_iteration.md)

## MNIST

The Gram model often generated broken strokes. In a held-image diagnostic, supplying aligned coarse feature directions with Gaussian magnitudes and fine detail recovered 87.3% of the held digit identities. Shuffling those directions across images reduced recovery to 10.6%. This points to missing coordination among the coarse features in unconditional samples. [Gram weights](https://github.com/diegobonilla98/Invertible-Transformer/releases/download/generative-checkpoints-v1/mnist-gram-copula-5000.pt) · [Diagnostic record](results/mnist_coarse_direction.json)

## What the interventions showed

Disabling token transport in the trained CIFAR Gram flow cost 0.091 validation bpd while slightly improving alignment to real cross-frequency sign covariance. A fixed token reblocking spread the low-frequency coefficients across all sixteen tokens and weakened the learned alignment. The result gives a concrete distinction between value transport that helps likelihood and the spatial dependence required for coherent samples. [CIFAR ablation record](results/cifar_token_transport.json) · [Full diagnostic and reblocking history](https://github.com/diegobonilla98/Invertible-Transformer/blob/research-archive/research/generative_flow/coarse_frequency_iteration.md)
