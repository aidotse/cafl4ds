"""P1.3.0: the encoders at another input size — nothing moves at the built size, and every arm runs at the others."""

import copy
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F  # noqa: N812 - conventional alias
from torchvision.transforms import v2

from cafl4ds.models.heads import MAEDecoder
from cafl4ds.models.vit import TinyViTEncoder, interpolate_positions
from cafl4ds.models.vit_mae_pretrained import MAEPretrainedViTEncoder
from cafl4ds.ssl.augment import _crop, make_dino_crop, make_light_augment, make_ssl_augment, view_size
from cafl4ds.ssl.base import SSLMethod
from cafl4ds.ssl.dino import _crop_augment, build_dino
from cafl4ds.ssl.factory import build_barlow, build_mae, build_simsiam

_ARCH: dict[str, Any] = dict.fromkeys(("depth", "num_heads"), 2) | {"img_size": 32, "patch_size": 8, "embed_dim": 24}
_ARCH["mlp_ratio"] = 2.0


@pytest.fixture
def weights(tmp_path: Path) -> str:
    """A released checkpoint's stand-in, saved at the built size with its key names."""
    torch.manual_seed(0)
    state = TinyViTEncoder(**_ARCH).state_dict()
    path = tmp_path / "encoder.pth"
    torch.save({"model": {k.replace("patch_embed.", "patch_embed.proj."): v for k, v in state.items()}}, path)
    return str(path)


def _encoder(weights: str, input_size: int | list[int] | None = None) -> MAEPretrainedViTEncoder:
    return MAEPretrainedViTEncoder(weights, input_size=input_size, **_ARCH)


def _images(height: int, width: int, n: int = 4) -> torch.Tensor:
    return torch.rand(n, 3, height, width, generator=torch.Generator().manual_seed(1))


def _by_hand(encoder: MAEPretrainedViTEncoder, imgs: torch.Tensor) -> torch.Tensor:
    """The encoder's forward pass at the built size as it was before ``input_size``: no interpolation anywhere."""
    x = F.interpolate(imgs, size=32, mode="bilinear", align_corners=False) if imgs.shape[-1] != 32 else imgs
    x = encoder.patch_embed((x - encoder._mean) / encoder._std).flatten(2).transpose(1, 2) + encoder.pos_embed[:, 1:, :]
    x = torch.cat([(encoder.cls_token + encoder.pos_embed[:, :1, :]).expand(x.shape[0], -1, -1), x], dim=1)
    for block in encoder.blocks:
        x = block(x)
    return encoder.norm(x)


@pytest.mark.parametrize("shape", [(32, 32), (48, 80)])
def test_the_built_size_is_unchanged_bit_for_bit(weights: str, shape: tuple[int, int]) -> None:
    """Left alone, or set to the built size, the encoder gives exactly what it gave without the option."""
    imgs = _images(*shape)
    plain = _encoder(weights)
    expected = _by_hand(plain, imgs)
    assert torch.equal(plain(imgs), expected)
    assert torch.equal(_encoder(weights, 32)(imgs), expected)


@pytest.mark.parametrize("build", [build_simsiam, build_barlow, build_mae])
def test_a_training_step_at_the_built_size_is_unchanged(weights: str, build: Callable[..., SSLMethod]) -> None:
    """Loss and gradients agree to the last bit between no input size and the built one given as a pair."""
    grads = []
    for size in (None, [32, 32]):
        torch.manual_seed(3)
        method = build(_encoder(weights, size))
        method.training_step(_images(32, 32)).backward()
        grads.append({n: p.grad for n, p in method.named_parameters() if p.grad is not None})
    assert grads[0].keys() == grads[1].keys()
    assert all(torch.equal(g, grads[1][n]) for n, g in grads[0].items())


def test_a_square_view_is_drawn_as_before() -> None:
    """On a square size the crops are torchvision's defaults, draw for draw; a pair of equal sides counts as square."""
    imgs = _images(40, 56)
    default = v2.RandomResizedCrop(size=32, scale=(0.4, 1.0), antialias=True)
    for size in (32, (32, 32)):
        torch.manual_seed(5)
        expected = default(imgs)
        torch.manual_seed(5)
        assert torch.equal(_crop(size, (0.4, 1.0))(imgs), expected)


@pytest.mark.parametrize("size", [64, 40])
def test_dinos_crop_at_a_square_size_is_dinos_own(size: int) -> None:
    """The crop built for any size equals the method's own where that one exists."""
    imgs = _images(64, 64)
    torch.manual_seed(7)
    expected = _crop_augment(size, (0.25, 1.0), blur=1.0, solarize=0.2)(imgs)
    torch.manual_seed(7)
    assert torch.equal(make_dino_crop(size, (0.25, 1.0), blur=1.0, solarize=0.2)(imgs), expected)


def test_positions_follow_the_grid() -> None:
    """The built grid returns the positions themselves; another keeps a gradient along the image a gradient."""
    side, rows, columns = 4, 6, 10
    ramp = torch.arange(side, dtype=torch.float32)
    pos = torch.stack([ramp.repeat_interleave(side), ramp.repeat(side)], dim=1)[None]  # (row, column) as two channels
    assert interpolate_positions(pos, side, (side, side)) is pos
    out = interpolate_positions(pos, side, (rows, columns)).reshape(rows, columns, 2)
    assert torch.allclose(out[:, :, 0], out[:, :1, 0].expand(rows, columns), atol=1e-5)  # the row channel varies by row
    assert torch.allclose(out[:, :, 1], out[:1, :, 1].expand(rows, columns), atol=1e-5)
    assert (out[1:, 0, 0] > out[:-1, 0, 0]).all() and (out[0, 1:, 1] > out[0, :-1, 1]).all()


def test_a_grid_with_as_many_patches_as_the_built_one_is_still_interpolated(weights: str) -> None:
    """2 x 8 patches are as many as 4 x 4, but not the same places."""
    encoder = _encoder(weights, [16, 64])
    seen = encoder._embed_patches(torch.zeros(1, 3, 16, 64)) - encoder._embed_patches(torch.zeros(1, 3, 16, 64)).mean(1)
    wanted = interpolate_positions(encoder.pos_embed[:, 1:, :], 4, (2, 8))
    assert torch.allclose(seen, wanted - wanted.mean(1), atol=1e-5)


@pytest.mark.parametrize("size", [48, [32, 56]])
def test_every_arm_trains_at_another_size(weights: str, size: int | list[int]) -> None:
    """The views, the tokens and the reconstruction follow the input size, and the positions still learn."""
    height, width = (size, size) if isinstance(size, int) else size
    encoder = _encoder(weights, size)
    assert encoder.input_size == (height, width)
    assert encoder.tokens(_images(30, 50)).shape == (4, 1 + height * width // 64, 24)
    for build in (build_simsiam, build_mae):
        method = build(copy.deepcopy(encoder))
        views = method.make_views(_images(height, width))
        assert views is not None and views[0].shape[-2:] == (height, width)
        method.training_step(_images(height, width)).backward()
        assert method.encoder.pos_embed.grad is not None and method.encoder.pos_embed.grad.abs().sum() > 0
    assert isinstance(method.decoder, MAEDecoder)
    assert method.decoder.decoder_pos_embed.grad is not None
    assert method.decoder.decoder_pos_embed.grad.abs().sum() > 0


def test_dino_trains_at_a_larger_square_through_its_own_config(weights: str) -> None:
    """DINO needs only its crop sizes: its crops run at their own resolution already."""
    method = build_dino(
        _encoder(weights, 48), out_dim=16, hidden_dim=16, bottleneck_dim=8, global_size=48, local_size=24, n_local=2
    )
    method.set_horizon(4)
    method.training_step(_images(48, 48)).backward()
    assert method.student.pos_embed.grad is not None and method.student.pos_embed.grad.abs().sum() > 0


def test_checkpoints_load_at_every_input_size(weights: str) -> None:
    """The parameters keep the built size, so a method saved at one input size loads at another."""
    small, large = (build_mae(_encoder(weights, size)) for size in (None, [48, 80]))
    large.load_state_dict(small.state_dict())
    assert large.encoder.num_patches == small.encoder.num_patches == 16


def test_the_decoder_defaults_to_the_built_grid() -> None:
    """A caller that names no grid (or the built one) gets the decoder's own positions."""
    decoder = MAEDecoder(num_patches=16, encoder_dim=24, patch_size=8, decoder_dim=8, num_heads=2)
    latent, restore = torch.randn(2, 5, 24), torch.rand(2, 16).argsort(dim=1)
    assert torch.equal(decoder(latent, restore), decoder(latent, restore, grid=(4, 4)))
    assert not torch.allclose(decoder(latent, restore), decoder(latent, restore, grid=(2, 8)))


@pytest.mark.parametrize("augment", [make_ssl_augment, make_light_augment])
def test_a_wide_view_is_cropped_wide(augment: Callable[..., v2.Transform]) -> None:
    """On a 16:9 input the crop's aspect ratio is drawn around 16:9, so the view is not stretched."""
    crop = augment((36, 64)).transforms[0]
    assert crop.size == (36, 64)
    low, high = crop.ratio
    assert low < 64 / 36 < high
    assert (low * high) ** 0.5 == pytest.approx(64 / 36)


@pytest.mark.parametrize("size", [30, [32, 50], [4, 32]])
def test_a_size_that_holds_no_whole_patches_is_refused(weights: str, size: int | list[int]) -> None:
    """The error names the patch size."""
    with pytest.raises(ValueError, match="multiple of patch_size"):
        _encoder(weights, size)


def test_an_encoder_without_an_input_size_gives_its_square() -> None:
    """The torchvision ViT exposes only its grid."""
    encoder = torch.nn.Identity()
    encoder.num_patches, encoder.patch_size = 196, 16
    assert view_size(encoder) == 224
