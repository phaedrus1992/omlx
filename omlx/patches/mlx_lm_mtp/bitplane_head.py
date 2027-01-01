# SPDX-License-Identifier: Apache-2.0
"""Draft head that scores the vocabulary with AND and popcount.

On a GPU without tensor units, arithmetic limits a one-row pass over a large
head: a 2-bit and a 4-bit head take the same time. Here the head rows hold 2
bits and the hidden state 4 bits per element, both split into bit planes, so
one AND and one popcount cover 32 products and memory bandwidth is the limit.

The rows and the hidden state go through the same random rotation (random
signs, then a Hadamard transform). It spreads every row evenly over its
elements, so one scale per row is enough. The scores only rank candidates for
an exact rescore.
"""

from __future__ import annotations

from collections.abc import Iterable

import mlx.core as mx

from ...utils.hardware import get_apple_gpu_generation

WIDTH = 2048
_ROWS_PER_SIMDGROUP = 8
# Steps, in units of the RMS, of the uniform 2-bit and 4-bit quantizers with the
# least squared error on a normal distribution.
_ROW_STEP = 0.9957
_HIDDEN_STEP = 0.3352

# Element i = (k << 8) | (lane << 3) | s of a rotated vector is bit ``lane`` of
# word k * 8 + s in each plane. The transform runs over the low three bits in
# registers, over the lanes with shuffles, and over the high three bits after
# one exchange through threadgroup memory.
_ROTATE_SOURCE = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    threadgroup float shared[2048];
    threadgroup float squares[8];
    float v[8];
    float square = 0.0f;
    for (uint k = 0; k < 8; ++k) {
        const uint i = (sg << 8) | (lane << 3) | k;
        const float value = float(h[i]);
        square += value * value;
        v[k] = ((signs[i >> 5] >> (i & 31)) & 1) ? -value : value;
    }
    square = simd_sum(square);
    if (lane == 0) squares[sg] = square;
    for (uint s = 1; s < 8; s <<= 1) {
        for (uint k = 0; k < 8; ++k) {
            if (k & s) continue;
            const float a = v[k], b = v[k | s];
            v[k] = a + b;
            v[k | s] = a - b;
        }
    }
    for (uint s = 1; s < 32; s <<= 1) {
        for (uint k = 0; k < 8; ++k) {
            const float other = simd_shuffle_xor(v[k], ushort(s));
            v[k] = (lane & s) ? other - v[k] : other + v[k];
        }
    }
    for (uint k = 0; k < 8; ++k) shared[(sg << 8) | (lane << 3) | k] = v[k];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0; k < 8; ++k) v[k] = shared[(k << 8) | (lane << 3) | sg];
    for (uint s = 1; s < 8; s <<= 1) {
        for (uint k = 0; k < 8; ++k) {
            if (k & s) continue;
            const float a = v[k], b = v[k | s];
            v[k] = a + b;
            v[k | s] = a - b;
        }
    }
    // The unscaled transform turns the norm of h into the RMS of v.
    float total = 0.0f;
    for (uint i = 0; i < 8; ++i) total += squares[i];
    const float scale = 1.0f / (STEP * metal::sqrt(total) + 1e-20f);
    for (uint k = 0; k < 8; ++k) {
        const uint u = uint(metal::clamp(metal::rint(v[k] * scale + 7.5f), 0.0f, 15.0f));
        for (uint p = 0; p < 4; ++p) {
            const uint word = simd_or(((u >> p) & 1) << lane);
            if (lane == 0) bits[p * 64 + k * 8 + sg] = word;
        }
    }
""".replace("STEP", f"{_HIDDEN_STEP}f")

# With q in 0..3 and u in 0..15, a row scores
# scale * sum((q - 1.5) * (u - 7.5)) = scale * (sum(q * u) - 1.5 * sum(u) - center).
_SCORE_SOURCE = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint first = thread_position_in_grid.y * ROWS;
    const uint2 h0 = uint2(bits[lane], bits[32 + lane]);
    const uint2 h1 = uint2(bits[64 + lane], bits[96 + lane]);
    const uint2 h2 = uint2(bits[128 + lane], bits[160 + lane]);
    const uint2 h3 = uint2(bits[192 + lane], bits[224 + lane]);
    const uint2 u = popcount(h0) + 2 * popcount(h1) + 4 * popcount(h2) + 8 * popcount(h3);
    const float hidden = 1.5f * float(simd_sum(u.x + u.y));
    for (uint r = 0; r < ROWS; ++r) {
        const device uint* w = planes + (size_t)(first + r) * 128;
        const uint2 a = uint2(w[lane], w[32 + lane]);
        const uint2 b = uint2(w[64 + lane], w[96 + lane]);
        const uint2 s = popcount(a & h0) + 2 * (popcount(a & h1) + popcount(b & h0))
            + 4 * (popcount(a & h2) + popcount(b & h1))
            + 8 * (popcount(a & h3) + popcount(b & h2)) + 16 * popcount(b & h3);
        const uint dot = simd_sum(s.x + s.y);
        if (lane == 0) {
            const float2 c = float2(((const device half2*)row_terms)[first + r]);
            scores[first + r] = c.x * (float(dot) - hidden - c.y);
        }
    }
"""

_KERNELS: dict[str, object] = {}


def _kernel(name: str, inputs: list[str], output: str, source: str):
    kernel = _KERNELS.get(name)
    if kernel is None:
        kernel = _KERNELS[name] = mx.fast.metal_kernel(
            name=name, input_names=inputs, output_names=[output], source=source
        )
    return kernel


def supported(rows: int, width: int) -> bool:
    """Whether the head shape fits, on a GPU where this beats a 3-bit matmul."""
    return (
        get_apple_gpu_generation() == 13
        and width == WIDTH
        and rows % _ROWS_PER_SIMDGROUP == 0
    )


def _hadamard() -> mx.array:
    matrix = mx.ones((1, 1))
    while matrix.shape[0] < WIDTH:
        top = mx.concatenate([matrix, matrix], axis=1)
        matrix = mx.concatenate([top, mx.concatenate([matrix, -matrix], axis=1)])
    return matrix


def _pack(q: mx.array) -> mx.array:
    """Words ``[rows, 64]`` of one plane of ``q`` in the kernel's element order."""
    by_lane = q.reshape(-1, 8, 32, 8).transpose(0, 1, 3, 2).reshape(-1, 64, 32)
    return (by_lane << mx.arange(32, dtype=mx.uint32)).sum(axis=-1)


class BitplaneHead:
    """Approximate logits of a ``[rows, 2048]`` head, up to one positive factor."""

    def __init__(self, chunks: Iterable[mx.array]):
        flip = mx.random.bernoulli(0.5, (WIDTH,), key=mx.random.key(0))
        rotation = mx.where(flip, -1.0, 1.0)[:, None] * _hadamard()
        order = mx.arange(32, dtype=mx.uint32)
        self._signs = (flip.reshape(-1, 32).astype(mx.uint32) << order).sum(axis=-1)
        planes, scales, centers = [], [], []
        for chunk in chunks:
            turned = chunk.astype(mx.float32) @ rotation
            square = turned.square().sum(axis=-1, keepdims=True)
            step = _ROW_STEP * mx.sqrt(square / WIDTH) + 1e-20
            q = mx.clip(mx.round(turned / step + 1.5), 0, 3)
            # This scale makes the score of a row parallel to the hidden state exact.
            scales.append(square / ((q - 1.5) * turned).sum(axis=-1, keepdims=True))
            centers.append(7.5 * (q.sum(axis=-1, keepdims=True) - 1.5 * WIDTH))
            q = q.astype(mx.uint32)
            planes.append(mx.concatenate([_pack(q & 1), _pack(q >> 1)], axis=-1))
            mx.eval(planes[-1], scales[-1], centers[-1])
        scale = mx.nan_to_num(mx.concatenate(scales))
        terms = mx.concatenate([scale / scale.max(), mx.concatenate(centers)], axis=-1)
        self._planes = mx.concatenate(planes)
        self._terms = terms.astype(mx.float16)
        mx.eval(self._planes, self._terms, self._signs)

    def __call__(self, h: mx.array) -> mx.array:
        """Scores ``[1, rows]`` for one hidden state of 2048 elements."""
        bits = _kernel(
            "omlx_bitplane_rotate", ["h", "signs"], "bits", _ROTATE_SOURCE
        )(
            inputs=[h, self._signs],
            grid=(256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(256,)],
            output_dtypes=[mx.uint32],
        )[0]
        rows = self._planes.shape[0]
        return _kernel(
            "omlx_bitplane_score",
            ["planes", "row_terms", "bits"],
            "scores",
            _SCORE_SOURCE,
        )(
            inputs=[self._planes, self._terms, bits],
            template=[("ROWS", _ROWS_PER_SIMDGROUP)],
            grid=(32, rows // _ROWS_PER_SIMDGROUP, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(1, rows)],
            output_dtypes=[mx.float32],
        )[0]

