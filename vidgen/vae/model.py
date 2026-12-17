"""Part 3: causal 3D VAE — 4x temporal, 8x spatial compression, 16 channels.

Causality: every 3D conv pads the temporal axis only on the *past* side, so a
latent at t' depends only on input frames t <= f(t'). This is what makes
first-frame-solo encoding (T=4k+1 -> k+1 latents, T=1 -> 1 latent) and causal
chunked decoding possible. Spatial padding is symmetric.

Tiny geometry: [B,3,17,64,64] -> [B,16,5,8,8].
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalConv3d(nn.Module):
    """3D conv with past-only temporal padding (strictly causal in time)."""

    def __init__(self, in_ch: int, out_ch: int,
                 kernel: tuple = (3, 3, 3), stride: tuple = (1, 1, 1)):
        super().__init__()
        kt, kh, kw = kernel
        st, sh, sw = stride
        self.stride = stride
        # F.pad order: (w_l, w_r, h_l, h_r, t_l, t_r); past-only in time.
        # Spatial pad is (k-1)//2 (NOT k//2) so k=4,s=2 downsamples 64->32.
        self.pad = ((kw - 1) // 2, (kw - 1) // 2,
                    (kh - 1) // 2, (kh - 1) // 2,
                    kt - 1, 0)
        self.conv = nn.Conv3d(in_ch, out_ch, kernel, stride=stride, padding=0)

    def out_time(self, t_in: int) -> int:
        kt, st = self.conv.kernel_size[0], self.stride[0]
        return (t_in + (kt - 1) - kt) // st + 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, self.pad))


class FramewiseGroupNorm(nn.Module):
    """GroupNorm applied independently per time step.

    Standard GroupNorm3d-style normalization pools statistics over (C, T, H, W),
    which mixes future frames into past latents and breaks the causal receptive
    field. This variant normalizes each frame on its own (over C, H, W only),
    preserving strict temporal causality.
    """

    def __init__(self, num_groups: int, num_channels: int):
        super().__init__()
        self.gn = nn.GroupNorm(num_groups, num_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t, h, w = x.shape
        x = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        x = self.gn(x)
        return x.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4).contiguous()


class ResBlock3d(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.n1 = FramewiseGroupNorm(8, ch)
        self.c1 = CausalConv3d(ch, ch)
        self.n2 = FramewiseGroupNorm(8, ch)
        self.c2 = CausalConv3d(ch, ch)

    def forward(self, x):
        h = F.silu(self.n1(x))
        h = self.c1(h)
        h = F.silu(self.n2(h))
        return x + self.c2(h)


def _maybe_checkpoint(module, fn, x):
    """Run fn(x), recomputing activations in backward when the owning
    module has gradient checkpointing on (training + grad enabled only;
    eval/no-grad paths are byte-identical to the plain call)."""
    if getattr(module, "grad_checkpoint", False) and module.training \
            and torch.is_grad_enabled():
        return torch.utils.checkpoint.checkpoint(
            fn, x, use_reentrant=False)
    return fn(x)


# Output frames per temporal chunk when checkpointing. Segment-level
# checkpointing alone still OOMs a 16 GB T4 at 65f/crop320: the retained
# segment boundaries are ~7 GB and backward recompute of the largest
# full-res segment stacks another 5-7 GB on top. Chunking each segment
# along T (with the exact causal halo) caps the recompute peak at
# chunk size while keeping the math exact.
_CHUNK_OUT_FRAMES = 9


def _chunk_plan(kind: str, a: int, b: int, t_in: int):
    """(in_start, in_end, trim) for output frames [a, b) of a segment.

    The chunk runs fn on x[:, :, in_start:in_end] and keeps output
    frames [trim:trim + (b - a)]. Halo frames are included so every
    kept output frame sees exactly the input frames it would in the
    unchunked call:
    - causal_h2: stride-1 causal conv kt=3 (in_conv/down3/out_conv),
      output t reads input t-2..t.
    - causal_h4: ResBlock (two causal kt=3 convs; decoder in+mid),
      output t reads input t-4..t. FramewiseGroupNorm is per-frame.
    - down2: causal kt=3 stride-2 (down1/down2), output o reads
      input 2o-2..2o.
    - transp1: ConvTranspose kt=3 stride-1 pad=1 (up3), output t
      reads input t-1..t+1.
    - transp2: ConvTranspose kt=3 stride-2 pad=1 (up2/up1), output
      o reads input around o/2 (one extra halo frame each side).
    Pointwise silu/tanh around a segment do not change the plan.
    """
    if kind == "causal_h2" or kind == "causal_h4":
        halo = 2 if kind == "causal_h2" else 4
        in_start = max(0, a - halo)
        return in_start, b, a - in_start
    if kind == "down2":
        in_start = max(0, 2 * a - 2)
        in_end = min(t_in, 2 * b - 1)
        return in_start, in_end, a - in_start // 2
    if kind == "transp1":
        in_start = max(0, a - 1)
        in_end = min(t_in, b + 1)
        return in_start, in_end, a - in_start
    if kind == "transp2":
        in_start = max(0, a // 2 - 1)
        in_end = min(t_in, b // 2 + 2)
        return in_start, in_end, a - 2 * in_start
    raise ValueError(f"unknown chunk kind {kind!r}")


def _out_frames(kind: str, t_in: int) -> int:
    if kind == "down2":
        return (t_in - 1) // 2 + 1
    if kind == "transp2":
        return 2 * t_in - 1
    return t_in


def _maybe_checkpoint_chunked(module, fn, x, kind: str):
    """Checkpoint fn(x) in temporal chunks (see _chunk_plan).

    Exact math: chunk outputs are sliced to the frames whose full
    receptive field was present and concatenated, so outputs and
    gradients match the unchunked call. Only the recompute peak in
    backward shrinks (chunk-sized instead of segment-sized)."""
    if not (getattr(module, "grad_checkpoint", False) and module.training
            and torch.is_grad_enabled()):
        return fn(x)
    t_in = x.shape[2]
    t_out = _out_frames(kind, t_in)
    if t_out <= _CHUNK_OUT_FRAMES:
        return torch.utils.checkpoint.checkpoint(
            fn, x, use_reentrant=False)
    parts = []
    for a in range(0, t_out, _CHUNK_OUT_FRAMES):
        b = min(t_out, a + _CHUNK_OUT_FRAMES)
        in_start, in_end, trim = _chunk_plan(kind, a, b, t_in)
        n = b - a

        def run(t, trim=trim, n=n):
            return fn(t)[:, :, trim:trim + n]

        parts.append(torch.utils.checkpoint.checkpoint(
            run, x[:, :, in_start:in_end], use_reentrant=False))
    return torch.cat(parts, dim=2)


class Encoder3d(nn.Module):
    """[B,3,T,H,W] -> mu, logvar [B,16,t,h,w] with 4x temporal / 8x spatial."""

    def __init__(self, latent_ch: int = 16, base_ch: int = 32):
        super().__init__()
        self.in_conv = CausalConv3d(3, base_ch)
        self.down1 = CausalConv3d(base_ch, base_ch * 2, kernel=(3, 4, 4), stride=(2, 2, 2))
        self.down2 = CausalConv3d(base_ch * 2, base_ch * 4, kernel=(3, 4, 4), stride=(2, 2, 2))
        self.down3 = CausalConv3d(base_ch * 4, base_ch * 4, kernel=(3, 3, 3), stride=(1, 2, 2))
        self.mid = ResBlock3d(base_ch * 4)
        self.grad_checkpoint = False
        self.mu = nn.Conv3d(base_ch * 4, latent_ch, 1)
        self.logvar = nn.Conv3d(base_ch * 4, latent_ch, 1)

    def forward(self, x):
        # Segment checkpointing: only segment-boundary tensors are kept
        # for backward; pad/silu/conv intermediates inside a segment are
        # recomputed. The big boundaries (192ch full-res etc.) remain,
        # but the duplicated intermediates that OOM a 16 GB T4 at
        # 65 frames x crop 320 do not.
        h = _maybe_checkpoint_chunked(self, self.in_conv, x, "causal_h2")
        h = _maybe_checkpoint_chunked(
            self, lambda t: F.silu(self.down1(t)), h, "down2")
        h = _maybe_checkpoint_chunked(
            self, lambda t: F.silu(self.down2(t)), h, "down2")
        h = _maybe_checkpoint_chunked(
            self, lambda t: F.silu(self.down3(t)), h, "causal_h2")
        h = _maybe_checkpoint_chunked(self, self.mid, h, "causal_h4")
        return self.mu(h), self.logvar(h)


class Decoder3d(nn.Module):
    """[B,16,t,h,w] -> [B,3,T,H,W] in [-1, 1]."""

    def __init__(self, latent_ch: int = 16, base_ch: int = 32):
        super().__init__()
        self.in_conv = nn.Conv3d(latent_ch, base_ch * 4, 1)
        self.mid = ResBlock3d(base_ch * 4)
        # mirror of down3 (3,3,3) s=(1,2,2): t -> t, h -> 2h
        self.up3 = nn.ConvTranspose3d(base_ch * 4, base_ch * 4, (3, 3, 3),
                                      stride=(1, 2, 2), padding=(1, 1, 1),
                                      output_padding=(0, 1, 1))
        # mirror of down2 (3,4,4) s=(2,2,2): t -> 2t-1, h -> 2h
        self.up2 = nn.ConvTranspose3d(base_ch * 4, base_ch * 2, (3, 4, 4),
                                      stride=(2, 2, 2), padding=(1, 1, 1))
        # mirror of down1 (3,4,4) s=(2,2,2): t -> 2t-1, h -> 2h
        self.up1 = nn.ConvTranspose3d(base_ch * 2, base_ch, (3, 4, 4),
                                      stride=(2, 2, 2), padding=(1, 1, 1))
        self.grad_checkpoint = False
        self.out_conv = CausalConv3d(base_ch, 3)

    def forward(self, z):
        h = _maybe_checkpoint_chunked(
            self, lambda t: self.mid(self.in_conv(t)), z, "causal_h4")
        h = _maybe_checkpoint_chunked(
            self, lambda t: F.silu(self.up3(t)), h, "transp1")
        h = _maybe_checkpoint_chunked(
            self, lambda t: F.silu(self.up2(t)), h, "transp2")
        h = _maybe_checkpoint_chunked(
            self, lambda t: F.silu(self.up1(t)), h, "transp2")
        return _maybe_checkpoint_chunked(
            self, lambda t: torch.tanh(self.out_conv(t)), h, "causal_h2")


class CausalVAE(nn.Module):
    """Full VAE with reparameterization + KL. Encoder is the causal path that
    matters for training latents; decoder is trained jointly."""

    def __init__(self, latent_ch: int = 16, base_ch: int = 32):
        super().__init__()
        self.encoder = Encoder3d(latent_ch, base_ch)
        self.decoder = Decoder3d(latent_ch, base_ch)
        self.latent_ch = latent_ch
        self.grad_checkpoint = False

    def set_grad_checkpoint(self, enabled: bool = True) -> None:
        """Toggle temporal-chunked gradient checkpointing (encoder +
        decoder). Recomputes segment intermediates in backward, one
        ~9-output-frame chunk at a time: the retained boundaries stay
        (~7 GB at 65f/crop320) but the recompute peak drops from
        segment-sized (5-7 GB, OOM on a 16 GB T4) to chunk-sized.
        Outputs/gradients are unchanged (exact recompute)."""
        self.grad_checkpoint = bool(enabled)
        self.encoder.grad_checkpoint = bool(enabled)
        self.decoder.grad_checkpoint = bool(enabled)

    def encode(self, x):
        return self.encoder(x)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * torch.clamp(logvar, -10, 10))
        return mu + std * torch.randn_like(std)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        # KL per element, averaged
        kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).mean()
        return recon, mu, logvar, kl


def infer_vae_shape(state_dict: dict) -> tuple[int, int]:
    """(latent_ch, base_ch) of a VAE state dict, read from the tensors.

    The state dict is the ground truth of a checkpoint's geometry:
    ``encoder.mu.weight`` has latent_ch output rows and
    ``encoder.in_conv.conv.weight`` has base_ch. Used so a checkpoint
    always loads into a VAE of ITS OWN shape, whatever preset the
    caller asked for (a pre-growth 16/32 Small checkpoint must not be
    poured into the grown 32/64 Small architecture).
    """
    try:
        latent_ch = int(state_dict["encoder.mu.weight"].shape[0])
        base_ch = int(state_dict["encoder.in_conv.conv.weight"].shape[0])
    except (KeyError, IndexError, AttributeError) as e:
        raise ValueError(
            "cannot infer VAE shape: state dict lacks "
            "encoder.mu.weight / encoder.in_conv.conv.weight") from e
    return latent_ch, base_ch


def build_vae(cfg=None, payload: dict | None = None) -> "CausalVAE":
    """Construct a CausalVAE with the right geometry for the caller.

    Precedence — a checkpoint's own shape always wins:
    1. ``payload`` (a VAE checkpoint dict): the shape is inferred from
       its ``vae`` tensors (EMA weights when the payload carries them,
       mirroring vidgen.checkpoint.vae_weights), falling back to the
       payload's stored ``config``.
    2. ``cfg`` (a VidgenConfig): the config's ``vae_latent_ch`` /
       ``vae_base_ch`` fields.
    3. Neither: the historical default, latent 16 / base 32.
    """
    if payload is not None:
        sd = None
        ema = payload.get("ema")
        if ema is not None and "vae" in ema:
            sd = ema["vae"]
        elif "vae" in payload:
            sd = payload["vae"]
        if sd is not None:
            latent_ch, base_ch = infer_vae_shape(sd)
            return CausalVAE(latent_ch, base_ch)
        stored = payload.get("config")
        if stored:
            return CausalVAE(int(stored.get("vae_latent_ch", 16)),
                             int(stored.get("vae_base_ch", 32)))
        raise ValueError("payload carries no VAE weights or config "
                         "to size a VAE from")
    if cfg is not None:
        return CausalVAE(int(cfg.vae_latent_ch), int(cfg.vae_base_ch))
    return CausalVAE()


def gradient_difference_loss(recon, x):
    """L1 between spatial/temporal gradients of recon and target.

    Pure, own-code sharpness term (no pretrained network): MSE alone
    rewards a blurry average, because a soft edge is wrong everywhere
    by a little; matching the *differences* between neighbouring
    pixels/frames punishes exactly that softness — an edge that is
    present in the target must be present, at the same place and
    strength, in the reconstruction. Zero when recon == x.
    """
    total = recon.new_zeros(())
    terms = 0
    for dim in (2, 3, 4):  # T, H, W
        if recon.shape[dim] > 1:
            total = total + F.l1_loss(
                recon.diff(dim=dim), x.diff(dim=dim))
            terms += 1
    return total / max(terms, 1)


def vae_loss(recon, x, kl, kl_weight: float = 1e-4, recon_weight: float = 1.0,
             l1_weight: float = 0.0, edge_weight: float = 0.0):
    """Total VAE loss: recon_weight * MSE + kl_weight * KL.

    ``recon_weight`` defaults to 1.0 (the historical loss); it exists so
    an experiment can rebalance reconstruction against KL pressure
    without editing code. Returns (total, recon, kl) with recon/kl the
    UNWEIGHTED terms, so logged numbers stay comparable across weights.

    Optional pure sharpness terms (both default 0.0 = historical loss,
    byte-identical totals): ``l1_weight`` adds an L1 reconstruction
    term (less prone than MSE to averaging two plausible pixel values
    into a blur), and ``edge_weight`` adds
    :func:`gradient_difference_loss`. Neither uses any pretrained
    model — perceptual losses powered by someone else's trained
    network are deliberately NOT used here.
    """
    recon_loss = F.mse_loss(recon, x)
    total = recon_weight * recon_loss + kl_weight * kl
    if l1_weight:
        total = total + l1_weight * F.l1_loss(recon, x)
    if edge_weight:
        total = total + edge_weight * gradient_difference_loss(recon, x)
    return total, recon_loss, kl
