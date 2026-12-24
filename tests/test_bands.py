"""Banding is only an optimisation: every pixel must be the one the whole-frame maths gives."""
import multiprocessing
import os

import numpy as np
import pytest

from hydrapy import Lfo, bands, noise, osc, voronoi
from hydrapy.backend_np import render_chain
from hydrapy.noise import _snoise3, snoise3

CHAINS = {
    'noise': lambda: noise(3, .1),
    'voronoi': lambda: voronoi(5, .3, .3).kaleid(6),
    'signal arguments': lambda: voronoi(Lfo(.2, lo=3, hi=9), .7, .9).modulate(noise(4), .2),
    'pattern arguments': lambda: osc(20, .1, .8).blend(noise(4), .5).modulate(voronoi(9), .1),
}


@pytest.mark.parametrize('name', CHAINS)
@pytest.mark.parametrize('threads', ['1', '3'])
def test_bands_give_the_whole_frame_picture_bit_for_bit(name, threads, monkeypatch):
    size = (211, 97)
    monkeypatch.setenv('HYDRAPY_THREADS', threads)
    monkeypatch.setattr(bands, 'BAND', size[0] * size[1])
    whole = render_chain(CHAINS[name](), t=1.25, size=size)
    bands._forget_pool()
    monkeypatch.setattr(bands, 'BAND', 1000)      # 4 rows a band, with a short last one
    banded = render_chain(CHAINS[name](), t=1.25, size=size)
    assert banded.dtype == whole.dtype
    np.testing.assert_array_equal(banded, whole)


def test_frames_wider_than_a_band_and_small_shapes(monkeypatch):
    monkeypatch.setattr(bands, 'BAND', 8)
    for shape in [(5, 40, 3), (1, 3, 3), (7, 3), (3,), (0, 4, 3)]:
        v = np.random.default_rng(1).uniform(-9, 9, shape).astype(np.float32)
        np.testing.assert_array_equal(snoise3(v), _snoise3(v))


def test_an_error_inside_a_band_reaches_the_caller(monkeypatch):
    monkeypatch.setattr(bands, 'BAND', 8)
    def broken(a):
        raise ValueError('bad pixel')
    with pytest.raises(ValueError, match='bad pixel'):
        bands.by_bands(broken, np.zeros((9, 9, 1)))


def _render(_):
    return float(render_chain(noise(3), size=(400, 300)).sum())


@pytest.mark.skipif(not hasattr(os, 'fork'), reason='needs fork')
@pytest.mark.filterwarnings('ignore::DeprecationWarning')
def test_a_forked_child_starts_its_own_threads():
    here = _render(0)       # the pool now exists in this process
    with multiprocessing.get_context('fork').Pool(1) as pool:
        assert pool.map_async(_render, [0]).get(timeout=30) == [here]
