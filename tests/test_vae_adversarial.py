"""Sharpness training: PatchGAN critic + pure edge/L1 losses.

Protocol checks live here too: the adversarial path must be our own
random-init model and the loss path must contain no pretrained
perceptual network (no LPIPS/VGG-style borrowed brain).
"""

import inspect
import re

import torch
import torch.nn.functional as F

import vidgen.vae.discriminator as disc_mod
import vidgen.vae.model as vae_mod
from vidgen.train_vae import VAETrainer
from vidgen.vae.discriminator import (
    PatchDiscriminator3d, discriminator_hinge_loss, generator_hinge_loss,
)
from vidgen.vae.model import gradient_difference_loss, vae_loss


def test_patch_discriminator_patch_shape():
    disc = PatchDiscriminator3d().eval()
    x = torch.rand(1, 3, 9, 64, 64) * 2 - 1
    with torch.no_grad():
        logits = disc(x)
    # Patch logits: spatial 8x down, one channel, not a single scalar.
    assert logits.shape[0] == 1 and logits.shape[1] == 1
    assert logits.shape[3] == 8 and logits.shape[4] == 8
    assert logits.numel() > 1


def test_hinge_losses_behave():
    real_good = torch.full((1, 1, 2, 2, 2), 2.0)
    fake_bad = torch.full((1, 1, 2, 2, 2), -2.0)
    assert float(discriminator_hinge_loss(real_good, fake_bad)) == 0.0
    assert float(generator_hinge_loss(fake_bad)) == 2.0
    # A critic that scores fakes as real is punished.
    assert float(discriminator_hinge_loss(real_good, real_good)) > 0.0


def test_gradient_loss_zero_for_identical_and_punishes_blur():
    torch.manual_seed(0)
    x = torch.rand(1, 3, 5, 32, 32) * 2 - 1
    assert float(gradient_difference_loss(x, x)) == 0.0
    blurred = F.avg_pool3d(x, kernel_size=(1, 3, 3), stride=1,
                           padding=(0, 1, 1))
    sharp_term = float(gradient_difference_loss(blurred, x))
    mse_term = float(F.mse_loss(blurred, x))
    assert sharp_term > 0.0
    # The edge term must see the blur clearly, not as a rounding error.
    assert sharp_term > mse_term


def test_vae_loss_defaults_unchanged_and_sharp_terms_add():
    torch.manual_seed(0)
    x = torch.rand(1, 3, 5, 16, 16) * 2 - 1
    recon = x + 0.1 * torch.randn_like(x)
    kl = torch.tensor(0.5)
    base, recon_l, kl_l = vae_loss(recon, x, kl)
    sharp, _, _ = vae_loss(recon, x, kl, l1_weight=0.5, edge_weight=0.5)
    assert float(sharp) > float(base)
    assert recon_l.shape == () and kl_l is kl


def test_sharpness_path_purity():
    src = inspect.getsource(vae_mod) + inspect.getsource(disc_mod)
    for banned in (r"(?:import|from)\s+lpips", r"(?:import|from)\s+torchvision",
                   r"\bvgg\d*\s*\(", r"from_pretrained",
                   r"pretrained\s*=\s*True"):
        assert not re.search(banned, src, re.IGNORECASE), banned
    # The critic is a plain nn.Module built in code: random init only.
    disc = PatchDiscriminator3d()
    assert sum(p.numel() for p in disc.parameters()) > 0


def test_trainer_adversarial_step_and_checkpoint_roundtrip(tmp_path):
    tr = VAETrainer(preset="tiny", num_clips=8, batch_size=2,
                    device="cpu", ckpt_dir=str(tmp_path),
                    disc_weight=0.1, edge_weight=0.5, l1_weight=0.5)
    assert tr.disc is not None
    rec = tr.train_step()
    assert torch.isfinite(torch.tensor(rec["loss"]))
    assert "adv" in rec and "disc" in rec and "edge" in rec
    path = str(tmp_path / "ck.pt")
    tr.save(path)
    tr2 = VAETrainer.resume(path, num_clips=8, batch_size=2,
                            device="cpu", ckpt_dir=str(tmp_path))
    assert tr2.disc is not None
    assert tr2.disc_weight == 0.1 and tr2.edge_weight == 0.5
    rec2 = tr2.train_step()
    assert torch.isfinite(torch.tensor(rec2["loss"]))


def test_trainer_crop_option_preserved():
    # The --crop feature (remote, Nov 22) must survive the sharpness
    # merge: the trainer accepts it and records it only when set.
    tr = VAETrainer(preset="tiny", num_clips=8, batch_size=2,
                    device="cpu", crop=320)
    assert tr.crop == 320
    assert tr.state_dict()["train_config"]["crop"] == 320
    tr2 = VAETrainer(preset="tiny", num_clips=8, batch_size=2, device="cpu")
    assert "crop" not in tr2.state_dict()["train_config"]


def test_trainer_default_has_no_discriminator():
    tr = VAETrainer(preset="tiny", num_clips=8, batch_size=2, device="cpu")
    assert tr.disc is None
    payload = tr.state_dict()
    assert "disc" not in payload
    assert "disc_weight" not in payload["train_config"]
