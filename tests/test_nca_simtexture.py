"""Exercise compiled exports with actual float render targets, not string checks."""
import numpy as np
import pytest
from hydrapy.nca import NCAModel, export_simtexture_glsl, step_np, visible


def test_reject_unsupported_models_and_options():
    with pytest.raises(ValueError, match='four'):
        export_simtexture_glsl(NCAModel.random(channels=8))
    for rate in (-1, 2, float('nan')):
        with pytest.raises(ValueError):
            export_simtexture_glsl(NCAModel.random(channels=4), rate=rate)
    for seed in (float('nan'), float('inf'), 1e100):
        with pytest.raises(ValueError):
            export_simtexture_glsl(NCAModel.random(channels=4), seed=seed)
    m = NCAModel.random(channels=4)
    m.w1[0, 0] = np.inf
    with pytest.raises(ValueError, match='finite'):
        export_simtexture_glsl(m)


@pytest.mark.parametrize('rate', [0.0, 1.0])
def test_float_gpu_matches_numpy_and_seed_semantics(rate):
    moderngl = pytest.importorskip('moderngl')
    ctx = moderngl.create_standalone_context(backend='egl', require=330)
    model = NCAModel.random(channels=4, hidden=12, scale=.01)
    shaders = export_simtexture_glsl(model, rate=rate)
    vertex = '''#version 330 core
out vec2 uv;
void main(){vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);uv=p;gl_Position=vec4(p*2.-1.,0,1);}
'''
    prog = ctx.program(vertex_shader=vertex, fragment_shader=shaders['step'])
    vao = ctx.vertex_array(prog, [])
    tex = [ctx.texture((13, 11), 4, dtype='f4') for _ in range(2)]
    fb = [ctx.framebuffer([t]) for t in tex]
    for t in tex:
        t.filter = (moderngl.LINEAR, moderngl.LINEAR)
    prog['previousState'] = 0
    prog['dt'] = 1 / 15
    if 'seedCount' in prog:
        prog['seedCount'] = 0
    prog['initializing'] = True
    fb[0].use(); tex[1].use(); vao.render(vertices=3)
    assert not np.frombuffer(tex[0].read(), np.float32).any()
    prog['initializing'] = False
    state = np.random.default_rng(5).normal(0, .1, (11, 13, 4)).astype('f4')
    tex[0].write(state.tobytes())
    for n in range(12):
        prog['time'] = n / 15
        tex[n % 2].use(); fb[1 - n % 2].use(); vao.render(vertices=3)
        state = step_np(model, state, n, rate=rate)
        actual = np.frombuffer(tex[1 - n % 2].read(), np.float32).reshape(state.shape)
        np.testing.assert_allclose(actual, state, atol=3e-6, rtol=3e-6)
    # Erase every cell, then add to channel 2; order and all-channel reset matter.
    seeds = np.zeros((32, 4), 'f4'); seeds[0] = [.5, .5, 2, -1]; seeds[1] = [.5, .5, 2, .25]
    channels = np.zeros(32, 'i4'); channels[1] = 2
    prog['seeds'].write(seeds.tobytes()); prog['seedChannels'].write(channels.tobytes())
    prog['seedCount'] = 2
    tex[0].use(); fb[1].use(); vao.render(vertices=3)
    expected = np.zeros_like(state); expected[..., 2] = .25
    np.testing.assert_array_equal(np.frombuffer(tex[1].read(), 'f4').reshape(state.shape), expected)
    display = ctx.program(vertex_shader=vertex, fragment_shader=shaders['display'])
    display['state'] = 0
    tex[1].use(); fb[0].use(); ctx.vertex_array(display, []).render(vertices=3)
    np.testing.assert_allclose(np.frombuffer(tex[0].read(), 'f4').reshape(state.shape), visible(expected))
    # An edge brush must wrap onto both sides, without erasing the center.
    tex[1].write(expected.tobytes())
    seeds[:] = 0; seeds[0] = [.99, .5, .15, -1]
    prog['seeds'].write(seeds.tobytes()); prog['seedCount'] = 1
    tex[1].use(); fb[0].use(); vao.render(vertices=3)
    target = step_np(model, expected, 11, rate=rate)
    yy, xx = np.mgrid[:11, :13]
    dx = np.abs((xx + .5) / 13 - .99)
    dx = np.minimum(dx, 1 - dx)
    mask = dx**2 + ((yy + .5) / 11 - .5)**2 < .15**2
    target[mask] = 0
    actual = np.frombuffer(tex[0].read(), 'f4').reshape(state.shape)
    np.testing.assert_allclose(actual, target, atol=3e-6, rtol=3e-6)
    assert mask[:, 0].any() and mask[:, -1].any() and not mask[:, 6].any()
    ctx.release()
