"""P1.3.0: the encoders at another input size — nothing moves at the built size, and every arm runs at the others."""

import copy
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F  # noqa: N812 - conventional alias
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.utils import instantiate
from torchvision.transforms import v2

from cafl4ds import cost
from cafl4ds.models.heads import MAEDecoder
from cafl4ds.models.vit import TinyViTEncoder, interpolate_positions
from cafl4ds.models.vit_mae_pretrained import MAEPretrainedViTEncoder
from cafl4ds.ssl.augment import _crop, make_dino_crop, make_light_augment, make_ssl_augment, view_size
from cafl4ds.ssl.base import SSLMethod
from cafl4ds.ssl.dino import DINO, build_dino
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


def _released_crop(size: int, scale: tuple[float, float], blur: float, solarize: float) -> v2.Transform:
    """DINO's crop at a square size as P1.2.5 ran it, written out apart from ours."""
    return v2.Compose(
        [
            v2.RandomResizedCrop(size=size, scale=scale, antialias=True),
            v2.RandomHorizontalFlip(p=0.5),
            v2.RandomApply([v2.ColorJitter(0.4, 0.4, 0.2, 0.1)], p=0.8),
            v2.RandomGrayscale(p=0.2),
            v2.RandomApply([v2.GaussianBlur(kernel_size=2 * (size // 20) + 1, sigma=(0.1, 2.0))], p=blur),
            v2.RandomSolarize(threshold=0.5, p=solarize),
        ]
    )


@pytest.mark.parametrize("size", [64, 40])
def test_dinos_crop_at_a_square_size_is_dinos_own(size: int) -> None:
    """The crop built for any size equals the square one, draw for draw."""
    imgs = _images(64, 64)
    torch.manual_seed(7)
    expected = _released_crop(size, (0.25, 1.0), blur=1.0, solarize=0.2)(imgs)
    torch.manual_seed(7)
    assert torch.equal(make_dino_crop(size, (0.25, 1.0), blur=1.0, solarize=0.2)(imgs), expected)


def _configured_dino(encoder: TinyViTEncoder, *overrides: str) -> DINO:
    """DINO as ``backbone=dino`` configures it for a drive, on a tiny encoder and a tiny head."""
    GlobalHydra.instance().clear()
    configs = Path(__file__).resolve().parents[2] / "cafl4ds" / "configs"
    tiny = ["ssl.checkpoint=null", "ssl.out_dim=16", "ssl.hidden_dim=16", "ssl.bottleneck_dim=8"]
    with initialize_config_dir(version_base=None, config_dir=str(configs)):
        config = compose("deploy", overrides=["backbone=dino", *tiny, *overrides])
    method = instantiate(config.ssl, encoder=encoder)
    assert isinstance(method, DINO)
    return method


def test_the_configured_dino_at_224_crops_as_released() -> None:
    """Nothing moves at the size every drive so far ran at: two crops of 224 px and ten of 96, draw for draw."""
    method = _configured_dino(TinyViTEncoder(img_size=224, patch_size=16, embed_dim=12, depth=1, num_heads=2))
    imgs, wide, near = _images(60, 80, n=2), (0.25, 1.0), (0.05, 0.25)
    crops = [_released_crop(224, wide, 1.0, 0.0), _released_crop(224, wide, 0.1, 0.2)]
    crops += [_released_crop(96, near, 0.5, 0.0)] * 10
    torch.manual_seed(11)
    expected = [crop(imgs) for crop in crops]
    after = torch.get_rng_state()
    torch.manual_seed(11)
    got = method.crops(imgs)
    assert len(got) == 12 and all(torch.equal(a, b) for a, b in zip(got, expected, strict=True))
    assert torch.equal(torch.get_rng_state(), after)


@pytest.mark.parametrize("size", [48, 384, [32, 56]])
def test_the_configured_dino_crops_at_the_encoders_input_size(weights: str, size: int | list[int]) -> None:
    """Another input size moves the crops with it, by the very sizes the cost of a step was measured at."""
    height, width = (size, size) if isinstance(size, int) else size
    crops = _configured_dino(_encoder(weights, size)).crops(_images(30, 50, n=1))
    assert {tuple(c.shape[-2:]) for c in crops[:2]} == {(height, width)}
    assert {tuple(c.shape[-2:]) for c in crops[2:]} == {cost.scaled_local_size((height, width), patch=8)}


def test_a_dino_crop_size_given_by_hand_is_used(weights: str) -> None:
    """A side or a pair, for the global and the local crops."""
    crops = _configured_dino(_encoder(weights, 48), "ssl.global_size=[32,40]", "ssl.local_size=16").crops(_images(9, 9))
    assert crops[0].shape[-2:] == (32, 40) and crops[2].shape[-2:] == (16, 16)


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


@pytest.mark.parametrize("size", [48, [32, 56]])
def test_dino_trains_at_another_size(weights: str, size: int | list[int]) -> None:
    """Its crops run at their own resolution, on interpolated positions, and the positions still learn."""
    method = build_dino(_encoder(weights, size), out_dim=16, hidden_dim=16, bottleneck_dim=8, n_local=2)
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
