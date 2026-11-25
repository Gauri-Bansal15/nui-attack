import numpy as np
import pytest

from nui.masks import MASKS, apply_nui, get_mask


@pytest.mark.parametrize("mid", list(MASKS))
def test_mask_shape_and_range(mid):
    m = get_mask(mid, 48, 64)
    assert m.shape == (48, 64)
    assert np.abs(m).max() <= 1.0 + 1e-6
    assert np.abs(m).max() > 0.5          # mask must actually vary
    assert m.std() > 0.05                  # ... and be spatially non-uniform


@pytest.mark.parametrize("mid", list(MASKS))
def test_apply_range_and_identity(mid):
    img = np.random.RandomState(0).rand(32, 32, 3).astype(np.float32)
    out = apply_nui(img, mid, 0.6)
    assert out.shape == img.shape and out.min() >= 0 and out.max() <= 1
    assert not np.allclose(out, img)
    assert np.allclose(apply_nui(img, mid, 0.0), img)   # strength 0 = no attack


def test_masks_are_distinct():
    ms = [get_mask(i, 32, 32).ravel() for i in MASKS]
    for i in range(len(ms)):
        for j in range(i + 1, len(ms)):
            assert not np.allclose(ms[i], ms[j])


def test_invalid_id():
    with pytest.raises(ValueError):
        get_mask(13, 8, 8)
