# Restormer: Efficient Transformer for High-Resolution Image Restoration
# Syed Waqas Zamir, Aditya Arora, Salman Khan, Munawar Hayat,
# Fahad Shahbaz Khan, and Ming-Hsuan Yang
# https://arxiv.org/abs/2111.09881
# Source: https://github.com/swz30/Restormer (MIT License)
#
# Adapted for multi-frame RAW → linear RGB baseline:
# - Removed input residual (inp_channels != out_channels)
# - Removed dual_pixel_task branch (not needed)
# Project-written additions at the end of this file (E009, DECISIONS D-020):
# - BayerDemosaic: bilinear demosaic of each night frame, a fixed (not learned) layer
# - DemosaicResidual: demosaiced frames in, output = first frame demosaiced + Restormer correction
# - MosaicResidual: mosaic planes in as before, output = first frame demosaiced + Restormer correction
# - build_model: picks the network from the checkpoint's model_args

import torch
import torch.nn as nn
import torch.nn.functional as F
import numbers

from einops import rearrange


##########################################################################
# Layer Norm

def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')

def to_4d(x, h, w):
    return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)

class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)
        assert len(normalized_shape) == 1
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma + 1e-5) * self.weight

class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)
        assert len(normalized_shape) == 1
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias

class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm, self).__init__()
        if LayerNorm_type == 'BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)


##########################################################################
# Gated-Dconv Feed-Forward Network (GDFN)
class FeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super(FeedForward, self).__init__()
        hidden_features = int(dim * ffn_expansion_factor)
        self.project_in = nn.Conv2d(dim, hidden_features * 2, kernel_size=1, bias=bias)
        self.dwconv = nn.Conv2d(hidden_features * 2, hidden_features * 2, kernel_size=3,
                                stride=1, padding=1, groups=hidden_features * 2, bias=bias)
        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x = F.gelu(x1) * x2
        x = self.project_out(x)
        return x


##########################################################################
# Multi-DConv Head Transposed Self-Attention (MDTA)
class Attention(nn.Module):
    def __init__(self, dim, num_heads, bias):
        super(Attention, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(dim * 3, dim * 3, kernel_size=3, stride=1, padding=1,
                                     groups=dim * 3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)
        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)
        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)
        out = (attn @ v)
        out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)
        out = self.project_out(out)
        return out


##########################################################################
class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, LayerNorm_type):
        super(TransformerBlock, self).__init__()
        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.attn = Attention(dim, num_heads, bias)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


##########################################################################
# Overlapped image patch embedding with 3x3 Conv
class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_c=3, embed_dim=48, bias=False):
        super(OverlapPatchEmbed, self).__init__()
        self.proj = nn.Conv2d(in_c, embed_dim, kernel_size=3, stride=1, padding=1, bias=bias)

    def forward(self, x):
        x = self.proj(x)
        return x


##########################################################################
# Resizing modules
class Downsample(nn.Module):
    def __init__(self, n_feat):
        super(Downsample, self).__init__()
        self.body = nn.Sequential(
            nn.Conv2d(n_feat, n_feat // 2, kernel_size=3, stride=1, padding=1, bias=False),
            nn.PixelUnshuffle(2))

    def forward(self, x):
        return self.body(x)

class Upsample(nn.Module):
    def __init__(self, n_feat):
        super(Upsample, self).__init__()
        self.body = nn.Sequential(
            nn.Conv2d(n_feat, n_feat * 2, kernel_size=3, stride=1, padding=1, bias=False),
            nn.PixelShuffle(2))

    def forward(self, x):
        return self.body(x)


##########################################################################
# Restormer (adapted for multi-frame RAW → linear RGB)
class Restormer(nn.Module):
    """Project adaptation of Restormer. The output convolution predicts linear
    camera RGB directly, with no RGB input skip or output transfer function.
    Input layout is selected by the dataset. Height and width must be multiples of 8.
    """
    def __init__(self,
        inp_channels=3,
        out_channels=3,
        dim=48,
        num_blocks=[4, 6, 6, 8],
        num_refinement_blocks=4,
        heads=[1, 2, 4, 8],
        ffn_expansion_factor=2.66,
        bias=False,
        LayerNorm_type='WithBias',
    ):
        super(Restormer, self).__init__()

        self.patch_embed = OverlapPatchEmbed(inp_channels, dim)

        self.encoder_level1 = nn.Sequential(*[
            TransformerBlock(dim=dim, num_heads=heads[0],
                             ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias, LayerNorm_type=LayerNorm_type)
            for _ in range(num_blocks[0])])

        self.down1_2 = Downsample(dim)
        self.encoder_level2 = nn.Sequential(*[
            TransformerBlock(dim=int(dim * 2**1), num_heads=heads[1],
                             ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias, LayerNorm_type=LayerNorm_type)
            for _ in range(num_blocks[1])])

        self.down2_3 = Downsample(int(dim * 2**1))
        self.encoder_level3 = nn.Sequential(*[
            TransformerBlock(dim=int(dim * 2**2), num_heads=heads[2],
                             ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias, LayerNorm_type=LayerNorm_type)
            for _ in range(num_blocks[2])])

        self.down3_4 = Downsample(int(dim * 2**2))
        self.latent = nn.Sequential(*[
            TransformerBlock(dim=int(dim * 2**3), num_heads=heads[3],
                             ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias, LayerNorm_type=LayerNorm_type)
            for _ in range(num_blocks[3])])

        self.up4_3 = Upsample(int(dim * 2**3))
        self.reduce_chan_level3 = nn.Conv2d(int(dim * 2**3), int(dim * 2**2),
                                            kernel_size=1, bias=bias)
        self.decoder_level3 = nn.Sequential(*[
            TransformerBlock(dim=int(dim * 2**2), num_heads=heads[2],
                             ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias, LayerNorm_type=LayerNorm_type)
            for _ in range(num_blocks[2])])

        self.up3_2 = Upsample(int(dim * 2**2))
        self.reduce_chan_level2 = nn.Conv2d(int(dim * 2**2), int(dim * 2**1),
                                            kernel_size=1, bias=bias)
        self.decoder_level2 = nn.Sequential(*[
            TransformerBlock(dim=int(dim * 2**1), num_heads=heads[1],
                             ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias, LayerNorm_type=LayerNorm_type)
            for _ in range(num_blocks[1])])

        self.up2_1 = Upsample(int(dim * 2**1))

        self.decoder_level1 = nn.Sequential(*[
            TransformerBlock(dim=int(dim * 2**1), num_heads=heads[0],
                             ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias, LayerNorm_type=LayerNorm_type)
            for _ in range(num_blocks[0])])

        self.refinement = nn.Sequential(*[
            TransformerBlock(dim=int(dim * 2**1), num_heads=heads[0],
                             ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias, LayerNorm_type=LayerNorm_type)
            for _ in range(num_refinement_blocks)])

        self.output = nn.Conv2d(int(dim * 2**1), out_channels, kernel_size=3,
                                stride=1, padding=1, bias=bias)

    def forward(self, inp_img):
        inp_enc_level1 = self.patch_embed(inp_img)
        out_enc_level1 = self.encoder_level1(inp_enc_level1)

        inp_enc_level2 = self.down1_2(out_enc_level1)
        out_enc_level2 = self.encoder_level2(inp_enc_level2)

        inp_enc_level3 = self.down2_3(out_enc_level2)
        out_enc_level3 = self.encoder_level3(inp_enc_level3)

        inp_enc_level4 = self.down3_4(out_enc_level3)
        latent = self.latent(inp_enc_level4)

        inp_dec_level3 = self.up4_3(latent)
        inp_dec_level3 = torch.cat([inp_dec_level3, out_enc_level3], 1)
        inp_dec_level3 = self.reduce_chan_level3(inp_dec_level3)
        out_dec_level3 = self.decoder_level3(inp_dec_level3)

        inp_dec_level2 = self.up3_2(out_dec_level3)
        inp_dec_level2 = torch.cat([inp_dec_level2, out_enc_level2], 1)
        inp_dec_level2 = self.reduce_chan_level2(inp_dec_level2)
        out_dec_level2 = self.decoder_level2(inp_dec_level2)

        inp_dec_level1 = self.up2_1(out_dec_level2)
        inp_dec_level1 = torch.cat([inp_dec_level1, out_enc_level1], 1)
        out_dec_level1 = self.decoder_level1(inp_dec_level1)

        out_dec_level1 = self.refinement(out_dec_level1)

        return self.output(out_dec_level1)


##########################################################################
# Project-written (E009, DECISIONS D-020)

class BayerDemosaic(nn.Module):
    """Bilinear demosaic of single-plane BGGR mosaics, one plane per frame: (B, F, H, W) -> (B, 3F, H, W).

    Output channels are R, G, B of frame 0, then of frame 1, and so on. Each colour plane keeps
    its own samples and fills the others with the mean of the nearest samples of that colour
    (normalised convolution, so image borders average only the samples that exist).
    Night exports are BGGR: B at (0, 0), G at (0, 1) and (1, 0), R at (1, 1), checked against the
    label on 10 test samples (E006 README). Crops must start on even rows and columns; data.py
    crops at multiples of 8.
    """

    def __init__(self):
        super().__init__()
        pattern = torch.zeros(3, 2, 2)
        pattern[0, 1, 1] = 1                  # R
        pattern[1, 0, 1] = pattern[1, 1, 0] = 1   # G
        pattern[2, 0, 0] = 1                  # B
        cross = torch.tensor([[0., 1, 0], [1, 4, 1], [0, 1, 0]])   # G: 4 direct neighbours
        box = torch.tensor([[1., 2, 1], [2, 4, 2], [1, 2, 1]])     # R, B: 2 or 4 neighbours
        self.register_buffer("pattern", pattern, persistent=False)
        self.register_buffer("kernel", torch.stack([box, cross, box])[:, None], persistent=False)

    def forward(self, x):
        b, f, h, w = x.shape
        if h % 2 or w % 2:
            raise ValueError(f"mosaic size {h}x{w} must be even")
        mask = self.pattern.repeat(1, h // 2, w // 2).to(x.dtype)
        planes = (x[:, :, None] * mask).reshape(b * f, 3, h, w)
        num = F.conv2d(planes, self.kernel.to(x.dtype), padding=1, groups=3)
        den = F.conv2d(mask[None], self.kernel.to(x.dtype), padding=1, groups=3)
        return (num / den).reshape(b, 3 * f, h, w)


class DemosaicResidual(nn.Module):
    """Night frames, demosaiced, into Restormer; output = first frame demosaiced + Restormer output.

    The first frame is the reference the label is aligned to: the degradation never drops it and
    never moves it (make_night_mef_data.py lines 341 and 452), and its mean per colour is 0.97-1.00
    times the label's on 10 test samples (E006 README). The output convolution starts at zero, so
    an untrained network returns the demosaiced first frame.
    """

    def __init__(self, frames, **restormer_args):
        super().__init__()
        self.demosaic = BayerDemosaic()
        self.body = Restormer(inp_channels=3 * frames, out_channels=3, **restormer_args)
        nn.init.zeros_(self.body.output.weight)

    def forward(self, x):
        with torch.autocast(x.device.type, enabled=False):   # float32 base, see MosaicResidual
            rgb = self.demosaic(x.float())
        return rgb[:, :3] + self.body(rgb).float()


class MosaicResidual(nn.Module):
    """Night mosaic planes into Restormer as before (E005); output = first frame demosaiced + Restormer output.

    Only the residual base is new: the first frame, demosaiced bilinearly by BayerDemosaic. The input
    is the same 8 mosaic planes as E001-E007 (the user's choice for E009, 2026-12-11, DECISIONS D-020).
    The output convolution starts at zero, so an untrained network returns the demosaiced first frame.
    """

    def __init__(self, frames, **restormer_args):
        super().__init__()
        self.demosaic = BayerDemosaic()
        self.body = Restormer(inp_channels=frames, out_channels=3, **restormer_args)
        nn.init.zeros_(self.body.output.weight)

    def forward(self, x):
        # The base stays in float32 under bf16 autocast (train.py --amp bf16): bfloat16 would round
        # every output pixel by up to 0.2% of its value before the network could correct it.
        with torch.autocast(x.device.type, enabled=False):
            base = self.demosaic(x[:, :1].float())
        return base + self.body(x).float()


class PlaneDemosaic(nn.Module):
    """Tele: one frame's three sparse colour planes (a pixel holds a value only in its own colour's plane) -> full RGB.

    The tele CFA ("Hex", p_stride 8 in Honor's base.py rgb_2_raw) repeats every 8 pixels: 4x4 blocks of R, G / G, B.
    Which pixels belong to a colour is read from the data, folded on the 8x8 period (majority of non-zero values), so
    neither the crop's phase nor a dark pixel matters. A missing value is the Gaussian-weighted mean (sigma 2.5 px,
    13x13) of the same colour's own pixels; a pixel's own value is kept. Project-written; plays the part of
    BayerDemosaic for night (E014).
    """

    def __init__(self, period=8, sigma=2.5, radius=6):
        super().__init__()
        self.period = period
        r = torch.arange(-radius, radius + 1, dtype=torch.float32)
        g = torch.exp(-r ** 2 / (2 * sigma ** 2))
        self.register_buffer("kernel", (g[:, None] * g[None, :])[None, None], persistent=False)

    def forward(self, planes):
        b, c, h, w = planes.shape
        p = self.period
        if h % p or w % p:
            raise ValueError(f"planes {h}x{w} must be multiples of {p}")
        present = (planes != 0).float().reshape(b, c, h // p, p, w // p, p).mean((2, 4))   # (b, c, p, p)
        mask = (present > 0.5).float().repeat(1, 1, h // p, w // p)
        pad = self.kernel.shape[-1] // 2
        smooth = lambda x: F.conv2d(x.reshape(b * c, 1, h, w), self.kernel, padding=pad).reshape(b, c, h, w)
        filled = smooth(planes * mask) / smooth(mask).clamp_min(1e-6)
        return torch.where(mask > 0, planes, filled)


class PlaneResidual(nn.Module):
    """Tele: the 15 input planes into Restormer; output = first frame's planes filled in (PlaneDemosaic) + Restormer output.

    The tele counterpart of MosaicResidual (E009), for E014 (user 2026-12-15: "加残差和 srgb loss"). The output
    convolution starts at zero, so an untrained network returns the filled-in first frame.
    """

    def __init__(self, frames, **restormer_args):
        super().__init__()
        self.demosaic = PlaneDemosaic()
        self.body = Restormer(inp_channels=frames, out_channels=3, **restormer_args)
        nn.init.zeros_(self.body.output.weight)

    def forward(self, x):
        with torch.autocast(x.device.type, enabled=False):   # base in float32, as MosaicResidual
            base = self.demosaic(x[:, :3].float())
        return base + self.body(x).float()


class HalfResConcat(nn.Module):
    """Restormer at half resolution, with the first features joined again before the output (E010).

    The structure a colleague of the user sent as a code fragment (user 2026-12-11, trained on the user's
    request of 2026-12-14); the layer names are the fragment's:

        inp_img = in_conv1_ds0(mosaics)                 512 -> 256
        ... backbone ...
        inp_dec_level1 = concat_3(decoder output, inp_img)
        Out_dec_level1 = in_conv1_up0(inp_dec_level1)   256 -> 512
        out_dec_level1 = out_conv2(...); out_conv1(...) -> RGB

    No demosaicing and no image residual. The fragment does not define the layers; chosen here:
      in_conv1_ds0  2x2 convolution, stride 2: one output pixel per Bayer cell, so every weight always
                    sees the same colour. 8 frames x 4 pixels = 32 values -> 48 channels, nothing is lost.
      backbone      the unchanged Restormer between its patch embedding and its output convolution.
      in_conv1_up0  convolution + PixelShuffle, as Restormer's own Upsample.
      out_conv2/1   3x3 convolutions with a GELU between them (two bare convolutions would act as one).
    Sides must be multiples of 16, and crops must start on even rows and columns (data.py: multiples of 8).
    """

    def __init__(self, frames, dim, **restormer_args):
        super().__init__()
        self.in_conv1_ds0 = nn.Conv2d(frames, dim, kernel_size=2, stride=2)
        self.body = Restormer(inp_channels=dim, out_channels=3, dim=dim, **restormer_args)
        self.body.patch_embed = nn.Identity()   # in_conv1_ds0 is the embedding
        self.body.output = nn.Identity()        # the body returns its 2*dim refined features
        self.in_conv1_up0 = nn.Sequential(nn.Conv2d(3 * dim, 4 * dim, 3, padding=1), nn.PixelShuffle(2))
        self.out_conv2 = nn.Conv2d(dim, dim, 3, padding=1)
        self.act = nn.GELU()
        self.out_conv1 = nn.Conv2d(dim, 3, 3, padding=1)

    def forward(self, x):
        if x.shape[-2] % 16 or x.shape[-1] % 16:
            raise ValueError(f"mosaic size {tuple(x.shape[-2:])} must be a multiple of 16")
        inp_img = self.in_conv1_ds0(x)
        features = torch.cat([self.body(inp_img), inp_img], 1)
        # float32 under bf16 autocast: bfloat16 would round every output pixel by up to 0.2% of its value.
        with torch.autocast(x.device.type, enabled=False):
            full = self.in_conv1_up0(features.float())
            return self.out_conv1(self.act(self.out_conv2(full)))


def build_model(model_args):
    """The network a checkpoint's model_args describe; runs before E009 have no "arch" key."""
    args = dict(model_args)
    arch = args.pop("arch", "restormer")
    if arch == "restormer":
        return Restormer(**args)
    if arch == "demosaic_residual":
        return DemosaicResidual(**args)
    if arch == "mosaic_residual":
        return MosaicResidual(**args)
    if arch == "halfres_concat":
        return HalfResConcat(**args)
    if arch == "plane_residual":
        return PlaneResidual(**args)
    raise ValueError(f"unknown arch {arch}")
