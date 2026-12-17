"""Part 3: VAE geometry, causality, round-trip."""

import torch

from vidgen.vae.model import CausalVAE


def test_vae_roundtrip_shape():
    vae = CausalVAE().eval()
    x = torch.rand(1, 3, 17, 64, 64) * 2 - 1
    with torch.no_grad():
        mu, logvar = vae.encode(x)
        assert mu.shape == (1, 16, 5, 8, 8), mu.shape
        assert logvar.shape == (1, 16, 5, 8, 8)
        z = vae.reparameterize(mu, logvar)
        recon = vae.decode(z)
    assert recon.shape == x.shape
    assert recon.min() >= -1.0 - 1e-5 and recon.max() <= 1.0 + 1e-5


def test_vae_first_frame_solo_encoding():
    vae = CausalVAE().eval()
    x = torch.rand(1, 3, 1, 64, 64) * 2 - 1
    with torch.no_grad():
        mu, _ = vae.encode(x)
    assert mu.shape == (1, 16, 1, 8, 8), "T=1 must encode to exactly 1 latent"


def test_vae_causal_receptive_field():
    """Perturbing only the last input frame must not change latents t' < 4."""
    vae = CausalVAE().eval()
    torch.manual_seed(0)
    x = torch.rand(1, 3, 17, 64, 64) * 2 - 1
    x2 = x.clone()
    x2[:, :, 16] = torch.rand(1, 3, 64, 64) * 2 - 1  # change last frame only
    with torch.no_grad():
        mu1, _ = vae.encode(x)
        mu2, _ = vae.encode(x2)
    early = (mu1[:, :, :4] - mu2[:, :, :4]).abs().max()
    assert early < 1e-5, f"future frame leaked into past latents: {early}"
    late = (mu1[:, :, 4:] - mu2[:, :, 4:]).abs().max()
    assert late > 1e-3, "last frame should affect the last latent"


def test_vae_grad_checkpoint_equivalence():
    """Segment checkpointing must be exact: same outputs and grads."""
    torch.manual_seed(0)
    vae = CausalVAE(latent_ch=16, base_ch=32).train()
    x = torch.rand(1, 3, 17, 64, 64) * 2 - 1
    def run():
        mu, logvar = vae.encode(x)
        recon = vae.decode(mu)
        loss = recon.pow(2).mean() + 1e-4 * (
            -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).mean())
        loss.backward()
        grads = {n: p.grad.clone() for n, p in vae.named_parameters()}
        return recon.detach(), mu.detach(), loss.detach(), grads
    recon0, mu0, loss0, grads0 = run()
    vae.zero_grad(set_to_none=True)
    vae.set_grad_checkpoint(True)
    recon1, mu1, loss1, grads1 = run()
    assert torch.equal(recon0, recon1)
    assert torch.equal(mu0, mu1)
    assert torch.equal(loss0, loss1)
    for n in grads0:
        assert torch.allclose(grads0[n], grads1[n], atol=1e-6), n
    vae.set_grad_checkpoint(False)
    assert not vae.encoder.grad_checkpoint
    assert not vae.decoder.grad_checkpoint


def test_temporal_chunked_checkpoint_equivalence():
    """Chunked checkpointing must be exact per segment type.

    T=65/33/17 exercise every chunk plan at R11 geometry (down2,
    transp2, transp1, causal halos); odd/small T cover edges. Same
    outputs and grads as the unchunked call (forward to float noise:
    chunk-shaped convs sum in a different order, ~1e-7)."""
    for t_frames in (65, 33, 17, 10, 5, 2, 1):
        torch.manual_seed(1)
        vae = CausalVAE(latent_ch=16, base_ch=32).train()
        x = torch.rand(1, 3, t_frames, 32, 32) * 2 - 1

        def run():
            mu, logvar = vae.encode(x)
            recon = vae.decode(mu)
            loss = recon.pow(2).mean() + 1e-4 * (
                -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).mean())
            loss.backward()
            grads = {n: p.grad.clone()
                     for n, p in vae.named_parameters()}
            return recon.detach(), mu.detach(), loss.detach(), grads

        recon0, mu0, loss0, grads0 = run()
        vae.zero_grad(set_to_none=True)
        vae.set_grad_checkpoint(True)
        recon1, mu1, loss1, grads1 = run()
        assert recon1.shape == recon0.shape, t_frames
        assert torch.allclose(recon0, recon1, atol=1e-6), t_frames
        assert torch.allclose(mu0, mu1, atol=1e-6), t_frames
        assert torch.allclose(loss0, loss1, atol=1e-6), t_frames
        for n in grads0:
            assert torch.allclose(grads0[n], grads1[n], atol=1e-6), (
                t_frames, n)
        vae.set_grad_checkpoint(False)
