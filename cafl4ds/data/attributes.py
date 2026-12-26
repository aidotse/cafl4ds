"""Attribute-carrying data sources for the P1.0.2 deployment-prototype diet.

Where a Phase-0 :class:`~cafl4ds.data.sources.DataSource` yields ``(images, labels)`` on a *single*
class axis, the deployment diet needs **two** axes over the same images:

* an **era-key** axis — the attribute the diet *orders on* (BDD's driving regime, ``(timeofday,
  weather)``), whose contiguous blocks become the correlated, nonstationary eras; and
* a **canary** axis — an attribute *orthogonal* to the ordering (BDD's ``scene``), used only to
  label the held-out probe set so the labelled canary reads something the diet did not sort by.

An :class:`AttributeSource` therefore returns :class:`AttributedImages` (images + both integer axes +
the default regime shift-walk order). Two concrete sources exist: :class:`BDD100KSource` over the real
BDD100K *images* + attributes, and :class:`SyntheticAttributeSource`, a network-free stand-in that
lets the whole rig — and its Tier-A wiring check — run from a fresh clone with no dataset. Images are
``float32`` ``[N, C, H, W]`` in ``[0, 1]``; both axes are integer ``[N]``.
"""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F  # noqa: N812 - conventional alias
from loguru import logger
from PIL import Image
from torchvision import transforms

# Priority ranks that define the default BDD shift-walk: daytime before dusk before night, and clear
# before progressively adverse weather. A regime's walk position is (timeofday_rank, weather_rank), so
# the default stream visits `daytime·clear → … → night·foggy` — a nonstationary drive. Unknown values
# sort last (rank = large) rather than crashing.
_TIMEOFDAY_RANK = {"daytime": 0, "dawn/dusk": 1, "night": 2}
_WEATHER_RANK = {"clear": 0, "partly cloudy": 1, "overcast": 2, "rainy": 3, "snowy": 4, "foggy": 5}
_UNKNOWN_ATTRS = frozenset({"undefined", "", None})


def as_float(images: torch.Tensor) -> torch.Tensor:
    """Frames as ``float32`` in ``[0, 1]`` — uint8 frames divided by 255, float frames unchanged."""
    return images.float().div_(255) if images.dtype == torch.uint8 else images


@dataclass(frozen=True)
class AttributedImages:
    """Loaded images with the diet's two attribute axes and the default shift-walk order.

    Attributes:
        images: Image batch ``[N, C, H, W]`` (``float32`` in ``[0, 1]``, or ``uint8`` in ``[0, 255]`` when a
            source holds compact frames — :func:`as_float` converts).
        era_key: Integer regime id per image ``[N]`` — the axis the diet orders eras on.
        canary: Integer canary label per image ``[N]`` — the orthogonal probe axis.
        regime_order: Regime ids in the default shift-walk order (a stream may override it).
        regime_names: Human-readable name per regime id (e.g. ``"daytime·clear"``).
        canary_names: Human-readable name per canary id (e.g. ``"city street"``).
        object_categories: Optional per-image detection-category counts (e.g. ``{"car": 4,
            "person": 1}``) aligned to ``images`` — the free label aggregate BDD's boxes give, used
            to tag each corpus leg. ``None`` when the source carries no detection labels (synthetic).
        stratum: Optional integer stratum id per image ``[N]`` — a coarse grouping of the regime
            axis (BDD: ``timeofday``) the canary can be stratified on, so a probe can read accuracy
            on the *earlier* regimes separately from the later ones (a forgetting read). ``None``
            when the source defines no strata.
        stratum_names: Human-readable name per stratum id (empty when ``stratum`` is ``None``).
        object_boxes: Optional per-image boxes as ``(category, area)`` pairs, ``area`` the share of the frame
            the box covers (P1.2.5's large-object task). ``None`` unless the source was asked for them.
        drivable: Optional per-image drivable-area share of each patch-grid cell ``[N, g, g]`` (P1.2.5's
            per-patch task); ``NaN`` where a frame has no drivable map. ``None`` unless asked for.
    """

    images: torch.Tensor
    era_key: torch.Tensor
    canary: torch.Tensor
    regime_order: list[int]
    regime_names: dict[int, str]
    canary_names: dict[int, str]
    object_categories: list[dict[str, int]] | None = None
    stratum: torch.Tensor | None = None
    stratum_names: dict[int, str] = field(default_factory=dict)
    object_boxes: list[list[tuple[str, float]]] | None = None
    drivable: torch.Tensor | None = None


class AttributeSource(ABC):
    """Produces :class:`AttributedImages` for the regime stream to order into a correlated diet."""

    @abstractmethod
    def load(self) -> AttributedImages:
        """Load the full dataset with both attribute axes into memory."""

    @property
    @abstractmethod
    def num_canary_classes(self) -> int:
        """Number of distinct canary (probe-axis) classes."""


class SyntheticAttributeSource(AttributeSource):
    """Network-free attributed images: canary-clustered patterns on an independent regime axis.

    Each image's *content* is determined by its canary class (a distinct random pattern → the probe
    is learnable and effective rank is meaningful), plus a small per-regime tint so the regimes are
    genuinely different distributions (so representation drift responds to the shift-walk). The regime
    axis is assigned **independently** of the canary, so eras are not trivially separable by the
    canary the probe reads — exactly the orthogonality the real diet has. Regimes can be made
    long-tailed to mirror rare driving conditions.
    """

    def __init__(
        self,
        num_regimes: int = 4,
        num_canary_classes: int = 4,
        per_cell: int = 24,
        img_size: int = 16,
        channels: int = 3,
        noise: float = 0.3,
        regime_tint: float = 0.15,
        long_tail: bool = True,
        seed: int = 0,
        geometry: bool = False,
        drivable_grid: int = 4,
    ) -> None:
        """Configure the synthetic attributed source.

        Args:
            num_regimes: Number of era-key regimes (the ordering axis).
            num_canary_classes: Number of canary (probe-axis) classes.
            per_cell: Base images per ``(regime, canary)`` cell before long-tail thinning.
            img_size: Image side length.
            channels: Number of channels.
            noise: Per-pixel Gaussian noise around each canary pattern.
            regime_tint: Magnitude of the per-regime additive tint (0 disables the shift).
            long_tail: If set, later regimes get geometrically fewer images (rare conditions).
            seed: RNG seed for reproducibility.
            geometry: Also give every image boxes (``car`` / ``bus``, random areas) and a drivable grid
                (the rows below a canary-dependent horizon) — the stand-in for BDD's geometry labels.
            drivable_grid: The drivable grid's side (the encoder's patch grid).
        """
        self._num_regimes = num_regimes
        self._num_canary = num_canary_classes
        self.per_cell = per_cell
        self.img_size = img_size
        self.channels = channels
        self.noise = noise
        self.regime_tint = regime_tint
        self.long_tail = long_tail
        self.seed = seed
        self.geometry = geometry
        self.drivable_grid = drivable_grid
        self._cache: AttributedImages | None = None

    @property
    def num_canary_classes(self) -> int:
        """The configured canary-class count."""
        return self._num_canary

    def _geometry(self, canary: torch.Tensor) -> tuple[list[list[tuple[str, float]]], torch.Tensor]:
        """Synthetic boxes and drivable grids: a car of random area on every image, a bus on half of them."""
        g = torch.Generator().manual_seed(self.seed + 1)
        boxes: list[list[tuple[str, float]]] = []
        for _ in range(canary.shape[0]):
            areas = (0.05 * torch.rand(2, generator=g)).tolist()
            boxes.append([("car", areas[0])] + ([("bus", areas[1])] if torch.rand(1, generator=g).item() < 0.5 else []))
        side = self.drivable_grid
        rows = torch.arange(side).view(1, side, 1).expand(canary.shape[0], side, side)
        horizon = (side // 2 + canary % 2).view(-1, 1, 1)  # drivable below a canary-dependent horizon
        return boxes, (rows >= horizon).float()

    def load(self) -> AttributedImages:
        """Generate the attributed images.

        Returns:
            :class:`AttributedImages` with canary-clustered content, an independent (optionally
            long-tailed) regime axis, and ``regime_order = 0..num_regimes-1``. Cached on the
            instance, so threading one source through several streams (the live + gate arms) decodes
            it once.
        """
        if self._cache is not None:
            return self._cache
        g = torch.Generator().manual_seed(self.seed)
        shape = (self.channels, self.img_size, self.img_size)
        canary_patterns = [torch.rand(shape, generator=g) for _ in range(self._num_canary)]
        regime_tints = [self.regime_tint * torch.rand(shape, generator=g) for _ in range(self._num_regimes)]
        images, era_key, canary = [], [], []
        for r in range(self._num_regimes):
            # Long-tail: regime r keeps ~per_cell / 2**r of the base count (at least 1 per canary).
            keep = max(1, self.per_cell // (2**r)) if self.long_tail else self.per_cell
            for k in range(self._num_canary):
                base = canary_patterns[k].unsqueeze(0) + regime_tints[r].unsqueeze(0)
                block = base + self.noise * torch.randn(keep, *shape, generator=g)
                images.append(block.clamp_(0.0, 1.0))
                era_key.append(torch.full((keep,), r, dtype=torch.long))
                canary.append(torch.full((keep,), k, dtype=torch.long))
        era_keys = torch.cat(era_key)
        canaries = torch.cat(canary)
        # Strata: the early and late halves of the walk (the synthetic stand-in for BDD's timeofday).
        late = (era_keys >= (self._num_regimes + 1) // 2).long()
        boxes, drivable = self._geometry(canaries) if self.geometry else (None, None)
        self._cache = AttributedImages(
            images=torch.cat(images),
            era_key=era_keys,
            canary=canaries,
            regime_order=list(range(self._num_regimes)),
            regime_names={r: f"regime{r}" for r in range(self._num_regimes)},
            canary_names={k: f"canary{k}" for k in range(self._num_canary)},
            object_categories=[_count_boxes(b) for b in boxes] if boxes is not None else None,
            stratum=late,
            stratum_names={0: "early", 1: "late"},
            object_boxes=boxes,
            drivable=drivable,
        )
        return self._cache


class BDD100KSource(AttributeSource):
    """The real BDD100K *images* with their driving attributes — the deployment substrate.

    Reads the BDD100K 100k-image set and the per-image attribute records (``weather`` / ``scene`` /
    ``timeofday``), mapping ``(timeofday, weather)`` to the **era-key** regime axis and ``scene`` to
    the orthogonal **canary** axis. Regime ids are assigned in shift-walk order (see the module
    ranks), so ``regime_order`` is simply ``0..R-1`` and lower ids are earlier-in-the-drive regimes.
    Images with an undefined attribute on either axis are skipped. Native BDD frames are 1280x720, so
    they are resized to ``img_size`` (also the low-memory portability lever). Video is *not* used.

    Expected layout under ``bdd_root`` (the canonical BDD100K distribution):
    ``images/100k/<split>/*.jpg`` and ``labels/bdd100k_labels_images_<split>.json`` — both overridable.
    """

    def __init__(
        self,
        bdd_root: str,
        split: str = "train",
        img_size: int = 128,
        max_images: int | None = None,
        images_dir: str | None = None,
        labels_file: str | None = None,
        min_canary_count: int = 0,
        pixel_dtype: str = "float32",
        cache_dir: str | None = None,
        scenes: list[str] | None = None,
        resize_mode: str = "squash",
        boxes: bool = False,
        drivable_dir: str | None = None,
        drivable_grid: int = 14,
        cap_after_filter: bool = False,
    ) -> None:
        """Configure the BDD100K source.

        Args:
            bdd_root: Root of the downloaded BDD100K distribution.
            split: Which split to load (``"train"`` or ``"val"``).
            img_size: Side length to resize the native 1280x720 frames to.
            max_images: If set, keep at most this many (attribute-valid) images: by default the first this many
                attribute-valid frames *before* the scene filters, so fewer survive them (P1.2.0's "first 14,000"
                kept 13,912); with ``cap_after_filter``, the first this many that pass them.
            images_dir: Override for the image directory (default ``<root>/images/100k/<split>``).
            labels_file: Override for the attributes JSON (default
                ``<root>/labels/bdd100k_labels_images_<split>.json``).
            min_canary_count: Drop images whose **scene** (canary class) has fewer than this many
                attribute-valid images. Real BDD has a long scene tail (e.g. ``tunnel`` ≈ a handful of
                frames) that cannot support a balanced held-out probe; this keeps the canary to
                probeable classes. ``0`` (default) keeps every observed scene — no change.
            pixel_dtype: How decoded frames are held: ``"float32"`` in ``[0, 1]`` (default), or
                ``"uint8"`` in ``[0, 255]`` — a quarter of the memory (BDD train at 224 px: ~10.5 GB
                instead of ~42 GB). :class:`~cafl4ds.data.regime.RegimeStream` converts uint8 frames to
                float on indexing (``/ 255``, bit-identical to the float32 decode).

            cache_dir: If set, the decoded frames and attributes are saved here on first load and reused by
                every later run with the same split, size, image cap, scene filter, labels file and dtype — a
                BDD-train decode at 224 px takes ~35 min, a cached load seconds. The decode is deterministic,
                so a cached load is identical to a fresh one.

            scenes: If set, keep only frames of these scenes (the canary classes), applied before
                ``min_canary_count``. P1.2 pins the three canary scenes so train and val agree: BDD train
                has 378 parking-lot frames (enough to pass a count filter), val only 49.
            resize_mode: ``"squash"`` (default) resizes the 16:9 frame straight to a square, narrowing
                it 1.78x horizontally; ``"center_crop"`` keeps the aspect ratio — resize the short side,
                then crop the centre square, dropping the frame's sides (the ImageNet evaluation
                convention). P1.2.0 compares the two on the frozen baseline.
            boxes: Also keep every box as ``(category, area)``, ``area`` its share of the native frame
                (:attr:`AttributedImages.object_boxes`; needs a labels file with ``box2d``).
            drivable_dir: A directory of BDD's drivable-area label-id maps (``<name>_drivable_id.png``, searched
                recursively; ids 0 background, 1 direct, 2 alternative — checked
                against BDD val's polygons, P1.2.5). Each frame's drivable share (direct or
                alternative) is pooled to a ``drivable_grid`` square grid, cropped as the frame is
                (:attr:`AttributedImages.drivable`). ``None`` (default) reads none.
            drivable_grid: The drivable grid's side — the encoder's patch grid (14 for ViT-B/16 at 224 px).
            cap_after_filter: Apply ``max_images`` after ``scenes`` and ``min_canary_count`` (P1.2 audit, A5;
                ``False`` = P1.2 as run). Joins the cache key only when set.

        Raises:
            ValueError: If ``pixel_dtype`` is neither ``"float32"`` nor ``"uint8"``, or ``resize_mode``
                is unknown.
        """
        if resize_mode not in ("squash", "center_crop"):
            raise ValueError(f"resize_mode must be 'squash' or 'center_crop'; got {resize_mode!r}.")
        self.scenes = list(scenes) if scenes else None
        self.resize_mode = resize_mode
        if pixel_dtype not in ("float32", "uint8"):
            raise ValueError(f"pixel_dtype must be 'float32' or 'uint8'; got {pixel_dtype!r}.")
        self.pixel_dtype = pixel_dtype
        self.cache_dir = cache_dir
        self.bdd_root = bdd_root
        self.split = split
        self.img_size = img_size
        self.max_images = max_images
        self._images_dir = images_dir
        self._labels_file = labels_file
        self.min_canary_count = min_canary_count
        self.boxes = boxes
        self.drivable_dir = drivable_dir
        self.drivable_grid = drivable_grid
        self.cap_after_filter = cap_after_filter
        self._num_canary = 0  # set on load (number of observed scenes)
        self._cache: AttributedImages | None = None

    @property
    def num_canary_classes(self) -> int:
        """Number of distinct scenes observed (populated by :meth:`load`)."""
        return self._num_canary

    def _paths(self) -> tuple[Path, Path]:
        """Resolve the image directory and attributes JSON, honouring the overrides."""
        images_dir = (
            Path(self._images_dir) if self._images_dir else Path(self.bdd_root) / "images" / "100k" / self.split
        )
        labels_file = (
            Path(self._labels_file)
            if self._labels_file
            else Path(self.bdd_root) / "labels" / f"bdd100k_labels_images_{self.split}.json"
        )
        return images_dir, labels_file

    def load(self) -> AttributedImages:
        """Parse the attribute records, decode the referenced images, and build both axes.

        Returns:
            :class:`AttributedImages` with regimes id'd in shift-walk order and scenes as the canary.

        The decoded result is cached on the instance: threading one source through the live and
        (optional) gate arms then decodes the corpus **once** rather than 2–3× per drive.

        Raises:
            FileNotFoundError: If the image directory or the attributes JSON is missing.
            ValueError: If no image survives attribute filtering.
        """
        if self._cache is None:
            self._cache = self._load_or_decode()
        return self._cache

    def _cache_path(self) -> Path | None:
        """The on-disk decode cache for this configuration (``None`` when caching is off)."""
        if not self.cache_dir:
            return None
        _, labels_file = self._paths()
        stat = labels_file.stat()
        parts: list[object] = [
            self.split,
            self.img_size,
            self.max_images,
            self.min_canary_count,
            self.pixel_dtype,
            self.scenes,
            self.resize_mode,
            str(labels_file.resolve()),
            stat.st_size,
            int(stat.st_mtime),
        ]
        # The geometry options join the key only when set, so every earlier cache keeps its name.
        if self.boxes:
            parts.append("boxes")
        if self.drivable_dir:
            parts.append(["drivable", str(Path(self.drivable_dir).resolve()), self.drivable_grid])
        if self.boxes and self.resize_mode == "center_crop":  # box shares clipped to the crop (P1.2 audit, A5)
            parts.append("boxes_clipped")
        if self.cap_after_filter and self.max_images is not None:
            parts.append("cap_after_filter")
        key = json.dumps(parts)
        digest = hashlib.sha256(key.encode()).hexdigest()[:16]
        return Path(self.cache_dir) / f"bdd_{self.split}_{self.img_size}px_{self.pixel_dtype}_{digest}.pt"

    def _load_or_decode(self) -> AttributedImages:
        """Load the decode from the on-disk cache when present; otherwise decode (and cache if configured)."""
        path = self._cache_path()
        if path is not None and path.is_file():
            data: AttributedImages = torch.load(path, weights_only=False)
            self._num_canary = len(data.canary_names)
            logger.info(f"BDD100KSource: loaded {data.canary.shape[0]} cached images from {path}")
            return data
        data = self._decode()
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_suffix(".partial")
            torch.save(data, partial)
            partial.replace(path)  # atomic: a concurrent reader never sees a half-written cache
            logger.info(f"BDD100KSource: cached the decode at {path}")
        return data

    def _filter_scenes(
        self, valid: list[tuple[Path, tuple[str, str], str, dict[str, int]]]
    ) -> list[tuple[Path, tuple[str, str], str, dict[str, int]]]:
        """Apply the ``scenes`` whitelist, then the ``min_canary_count`` rare-scene drop."""
        if self.scenes is not None:
            valid = [v for v in valid if v[2] in self.scenes]
        if self.min_canary_count > 0:
            valid = _drop_rare_scenes(valid, self.min_canary_count)
        return valid

    def _resize_transform(self) -> transforms.Compose:
        """PIL frame -> uint8 ``[3, img_size, img_size]``, by ``resize_mode`` (squash, or aspect-kept centre crop)."""
        if self.resize_mode == "squash":
            steps = [transforms.Resize((self.img_size, self.img_size))]
        else:  # center_crop: short side to img_size, then the centre square
            steps = [transforms.Resize(self.img_size), transforms.CenterCrop(self.img_size)]
        return transforms.Compose([*steps, transforms.PILToTensor()])

    def _decode(self) -> AttributedImages:
        """Parse the attribute records and decode the referenced images (the uncached work)."""
        images_dir, labels_file = self._paths()
        if not images_dir.is_dir():
            raise FileNotFoundError(
                f"BDD100K images not found at {images_dir}. Download the 100k images and arrange them "
                "under <bdd_root>/images/100k/<split>/ (see docs/experiments/phase1/P1.0/P1.0.2.md)."
            )
        if not labels_file.is_file():
            raise FileNotFoundError(
                f"BDD100K attributes JSON not found at {labels_file}. Download the labels and place them "
                "under <bdd_root>/labels/ (or pass labels_file=)."
            )
        records = json.loads(labels_file.read_text(encoding="utf-8"))
        # Collect (path, regime-tuple, scene, category-counts) for every attribute-valid, present image.
        valid: list[tuple[Path, tuple[str, str], str, dict[str, int]]] = []
        box_pixels: dict[Path, list[tuple[str, tuple[float, float, float, float]]]] = {}
        for rec in records:
            attrs = rec.get("attributes", {})
            timeofday, weather, scene = attrs.get("timeofday"), attrs.get("weather"), attrs.get("scene")
            if timeofday in _UNKNOWN_ATTRS or weather in _UNKNOWN_ATTRS or scene in _UNKNOWN_ATTRS:
                continue
            path = images_dir / rec["name"]
            if not path.is_file():
                continue
            valid.append((path, (timeofday, weather), scene, _count_categories(rec)))
            box_pixels[path] = _box_corners(rec) if self.boxes else []
            if self.max_images is not None and not self.cap_after_filter and len(valid) >= self.max_images:
                break
        if not valid:
            raise ValueError(f"no attribute-valid BDD100K images found under {images_dir}")

        valid = self._filter_scenes(valid)
        if self.max_images is not None and self.cap_after_filter:
            valid = valid[: self.max_images]

        regime_order, regime_id, regime_names = rank_regimes({r for _, r, _, _ in valid})
        scene_id, canary_names = _index_scenes({s for _, _, s, _ in valid})
        self._num_canary = len(scene_id)

        # Strata = timeofday, id'd in walk order (daytime → dawn/dusk → night).
        timeofdays = sorted({r[0] for _, r, _, _ in valid}, key=lambda t: (_TIMEOFDAY_RANK.get(t, 99), t))
        stratum_id = {t: i for i, t in enumerate(timeofdays)}

        # Decode as uint8 into one preallocated tensor (no list-then-stack copy); ToTensor's float is this / 255.
        resize = self._resize_transform()
        frames = torch.empty((len(valid), 3, self.img_size, self.img_size), dtype=torch.uint8)
        era_key, canary, stratum, categories = [], [], [], []
        frame_sizes: list[tuple[int, int]] = []
        for i, (path, regime, scene, cats) in enumerate(valid):
            with Image.open(path) as im:
                frames[i] = resize(im.convert("RGB"))
                frame_sizes.append((im.width, im.height))
            era_key.append(regime_id[regime])
            canary.append(scene_id[scene])
            stratum.append(stratum_id[regime[0]])
            categories.append(cats)
        boxes, drivable = self._geometry([v[0] for v in valid], box_pixels, frame_sizes)
        logger.info(
            f"BDD100KSource: loaded {len(valid)} images ({self.split}) at {self.img_size}px ({self.pixel_dtype}) "
            f"over {len(regime_order)} regimes, {len(scene_id)} scenes"
        )
        return AttributedImages(
            images=frames if self.pixel_dtype == "uint8" else frames.float().div_(255),
            era_key=torch.tensor(era_key, dtype=torch.long),
            canary=torch.tensor(canary, dtype=torch.long),
            regime_order=regime_order,
            regime_names=regime_names,
            canary_names=canary_names,
            object_categories=categories,
            stratum=torch.tensor(stratum, dtype=torch.long),
            stratum_names={i: t for t, i in stratum_id.items()},
            object_boxes=boxes,
            drivable=drivable,
        )

    def _geometry(
        self,
        paths: list[Path],
        box_pixels: dict[Path, list[tuple[str, tuple[float, float, float, float]]]],
        frame_sizes: list[tuple[int, int]],
    ) -> tuple[list[list[tuple[str, float]]] | None, torch.Tensor | None]:
        """The asked-for geometry per frame: box frame shares, and the pooled drivable grid (``NaN`` = no map).

        Under ``center_crop`` a box's share is of the crop: the box clipped to the frame's centre square, over the
        square's area (P1.2 audit, A5). Squashed, it is the box's share of the whole frame.

        Raises:
            ValueError: If boxes are asked of a labels file with no ``box2d`` geometry (BDD val's legacy file).
        """
        if self.boxes and not any(box_pixels.values()):
            raise ValueError(f"boxes=True, but {self._paths()[1]} carries no box2d geometry.")
        boxes = (
            [self._box_shares(box_pixels[p], size) for p, size in zip(paths, frame_sizes, strict=True)]
            if self.boxes
            else None
        )
        if not self.drivable_dir:
            return boxes, None
        maps = _drivable_maps(Path(self.drivable_dir))
        drivable = torch.full((len(paths), self.drivable_grid, self.drivable_grid), float("nan"))
        for i, path in enumerate(paths):
            if path.stem in maps:
                drivable[i] = self._drivable_share(maps[path.stem])
        return boxes, drivable

    def _box_shares(
        self, boxes: list[tuple[str, tuple[float, float, float, float]]], size: tuple[int, int]
    ) -> list[tuple[str, float]]:
        """``(category, share)`` per box: of the whole frame (squash), or clipped to the centre square (centre crop)."""
        width, height = size
        if self.resize_mode != "center_crop":
            return [(c, max(0.0, x2 - x1) * max(0.0, y2 - y1) / float(width * height)) for c, (x1, y1, x2, y2) in boxes]
        side = min(width, height)  # the frame's centre square, as _drivable_share crops the map
        left, top = (width - side) // 2, (height - side) // 2
        out = []
        for c, (x1, y1, x2, y2) in boxes:
            w = max(0.0, min(x2, left + side) - max(x1, left))
            h = max(0.0, min(y2, top + side) - max(y1, top))
            out.append((c, w * h / float(side * side)))
        return out

    def _drivable_share(self, path: Path) -> torch.Tensor:
        """A label-id map's drivable share (direct or alternative, ids ≥ 1) per grid cell, cropped as the frame is."""
        with Image.open(path) as im:
            ids = transforms.PILToTensor()(im)[0]  # [H, W] label ids
        mask = (ids >= 1).float()[None, None]
        if self.resize_mode == "center_crop":  # the frame's centre square (resize-then-crop keeps the same region)
            h, w = mask.shape[-2:]
            side = min(h, w)
            top, left = (h - side) // 2, (w - side) // 2
            mask = mask[..., top : top + side, left : left + side]
        return F.adaptive_avg_pool2d(mask, self.drivable_grid)[0, 0]


def _drivable_maps(root: Path) -> dict[str, Path]:
    """Image stem -> its drivable-area label-id map, for every ``<stem>_drivable_id.png`` under ``root``."""
    if not root.is_dir():
        raise FileNotFoundError(f"drivable-area maps not found at {root}.")
    return {p.name.removesuffix("_drivable_id.png"): p for p in root.rglob("*_drivable_id.png")}


def _box_corners(record: dict[str, object]) -> list[tuple[str, tuple[float, float, float, float]]]:
    """``(category, (x1, y1, x2, y2))`` in pixels for every box with ``box2d`` geometry in a BDD label record."""
    out = []
    labels = record.get("labels")
    for box in labels if isinstance(labels, list) else []:
        geometry = box.get("box2d") if isinstance(box, dict) else None
        if isinstance(geometry, dict):
            x1, y1, x2, y2 = (float(geometry[k]) for k in ("x1", "y1", "x2", "y2"))
            out.append((str(box.get("category")), (x1, y1, x2, y2)))
    return out


def frame_objects(
    labels_file: str | Path, names: Sequence[str], size: tuple[int, int] = (1280, 720)
) -> tuple[list[dict[str, int]], list[list[tuple[str, float]]] | None]:
    """The detection labels of named frames: category counts, and each box's ``(category, share of the whole frame)``.

    Args:
        labels_file: BDD's attributes JSON.
        names: The frames, by stem (``<clip>``), in the order wanted.
        size: The labelled frames' width and height.

    Returns:
        The counts and the boxes per frame (``None`` for boxes if the file holds no ``box2d`` geometry).

    Raises:
        KeyError: If the file has no record of a named frame.
    """
    wanted = set(names)
    records = {Path(r["name"]).stem: r for r in json.loads(Path(labels_file).read_text(encoding="utf-8"))}
    if missing := sorted(wanted - records.keys()):
        raise KeyError(f"{labels_file} has no labels for {len(missing)} of the frames asked for: {missing[:5]}.")
    area = float(size[0] * size[1])
    boxes = [
        [(c, max(0.0, x2 - x1) * max(0.0, y2 - y1) / area) for c, (x1, y1, x2, y2) in _box_corners(records[name])]
        for name in names
    ]
    return [_count_categories(records[name]) for name in names], boxes if any(boxes) else None


def _count_boxes(boxes: list[tuple[str, float]]) -> dict[str, int]:
    """A ``category -> count`` map over ``(category, area)`` boxes."""
    counts: dict[str, int] = {}
    for category, _ in boxes:
        counts[category] = counts.get(category, 0) + 1
    return counts


def rank_regimes(regimes: set[tuple[str, str]]) -> tuple[list[int], dict[tuple[str, str], int], dict[int, str]]:
    """Assign regime ids in shift-walk order, so ``regime_order`` is ``0..R-1``.

    Args:
        regimes: The observed ``(timeofday, weather)`` combinations.

    Returns:
        ``(regime_order, regime_id, regime_names)`` — the id list in walk order, the tuple→id map, and
        the id→name map. Ids follow ``(timeofday_rank, weather_rank)``, so id 0 is the earliest regime.
    """
    ordered = sorted(regimes, key=lambda tw: (_TIMEOFDAY_RANK.get(tw[0], 99), _WEATHER_RANK.get(tw[1], 99), tw))
    regime_id = {tw: i for i, tw in enumerate(ordered)}
    regime_names = {i: f"{tw[0]}·{tw[1]}" for tw, i in regime_id.items()}
    return list(range(len(ordered))), regime_id, regime_names


def _count_categories(record: dict[str, object]) -> dict[str, int]:
    """Count detection-box categories in a BDD label record (the free per-image object aggregate).

    Args:
        record: One BDD100K label record (its ``labels`` list holds the detection boxes, each with a
            ``category``); a record with no boxes yields an empty count.

    Returns:
        A ``category -> count`` map over the record's boxes.
    """
    counts: dict[str, int] = {}
    labels = record.get("labels")
    if isinstance(labels, list):
        for box in labels:
            category = box.get("category") if isinstance(box, dict) else None
            if isinstance(category, str):
                counts[category] = counts.get(category, 0) + 1
    return counts


def _drop_rare_scenes(
    valid: list[tuple[Path, tuple[str, str], str, dict[str, int]]], min_count: int
) -> list[tuple[Path, tuple[str, str], str, dict[str, int]]]:
    """Drop images whose scene (canary class) has fewer than ``min_count`` valid images.

    BDD's scene axis is long-tailed — rare scenes (``tunnel``, ``gas stations``) carry too few frames
    to reserve a balanced held-out probe. This trims those from the canary; the ordering (regime) axis
    is untouched beyond losing those few images.

    Args:
        valid: The collected ``(path, regime, scene, category-counts)`` tuples.
        min_count: The per-scene frame floor.

    Returns:
        The subset whose scene is populated enough to probe.

    Raises:
        ValueError: If no scene meets the floor.
    """
    scene_counts: dict[str, int] = {}
    for _, _, scene, _ in valid:
        scene_counts[scene] = scene_counts.get(scene, 0) + 1
    kept = {s for s, n in scene_counts.items() if n >= min_count}
    if not kept:
        raise ValueError(f"no BDD100K scene has >= {min_count} images (min_canary_count too high)")
    dropped = sorted(set(scene_counts) - kept)
    if dropped:
        logger.info(f"BDD100KSource: dropped rare scenes below min_canary_count={min_count}: {dropped}")
    return [v for v in valid if v[2] in kept]


def _index_scenes(scenes: set[str]) -> tuple[dict[str, int], dict[int, str]]:
    """Assign contiguous canary ids to the observed scenes (sorted for determinism).

    Args:
        scenes: The observed scene names.

    Returns:
        ``(scene_id, canary_names)`` — the name→id map and the id→name map.
    """
    ordered = sorted(scenes)
    scene_id = {s: i for i, s in enumerate(ordered)}
    return scene_id, {i: s for s, i in scene_id.items()}


def resize_images(images: torch.Tensor, img_size: int) -> torch.Tensor:
    """Bilinearly resize ``[N, C, H, W]`` images to ``img_size`` (the memory / portability lever).

    Args:
        images: Images ``[N, C, H, W]`` in ``[0, 1]``.
        img_size: Target side length.

    Returns:
        The resized images ``[N, C, img_size, img_size]``.
    """
    if images.shape[-1] == img_size and images.shape[-2] == img_size:
        return images
    return F.interpolate(images, size=img_size, mode="bilinear", align_corners=False, antialias=True)
