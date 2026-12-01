"""PatchGAN discriminator for adversarial VAE training (own model).

A small 3D PatchGAN, random-initialised and trained from scratch
alongside the VAE — no pretrained weights, no external model. It
judges local patches of a clip (real vs reconstructed) instead of
one score for the whole clip, which is what pressures the decoder
to restore local high-frequency detail (edges, texture, faces,
text) that pixel losses average away.

The discriminator is a TRAINING-ONLY critic: it is never part of
the shipped engine, sampling never loads it, and a VAE checkpoint
trained with it remains an ordinary CausalVAE checkpoint (the
discriminator state rides along separately, only when enabled).

Hinge loss (the VQGAN/GAN practice this follows): the generator
(VAE) minimises ``-mean(D(fake))``; the discriminator minimises
``relu(1 - D(real)) + relu(1 + D(fake))``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchDiscriminator3d(nn.Module):
    """[B,3,T,H,W] -> patch logits [B,1,T',H/8,W/8]."""

    def __init__(self, base_ch: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(3, base_ch, (3, 4, 4), stride=(1, 2, 2),
                      padding=(1, 1, 1)),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(base_ch, base_ch * 2, (3, 4, 4), stride=(2, 2, 2),
                      padding=(1, 1, 1)),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(base_ch * 2, base_ch * 4, (3, 3, 3),
                      stride=(1, 2, 2), padding=(1, 1, 1)),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(base_ch * 4, 1, (3, 3, 3), padding=(1, 1, 1)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def generator_hinge_loss(fake_logits: torch.Tensor) -> torch.Tensor:
    """What the VAE minimises: make the critic score fakes as real."""
    return -fake_logits.mean()


def discriminator_hinge_loss(real_logits: torch.Tensor,
                             fake_logits: torch.Tensor) -> torch.Tensor:
    """What the critic minimises: score reals >= 1, fakes <= -1."""
    return (F.relu(1.0 - real_logits).mean()
            + F.relu(1.0 + fake_logits).mean())
