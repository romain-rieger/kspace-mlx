"""Accurate complex FFT on the Apple GPU: a Metal kernel run through MLX.

Why: ``mx.fft`` on the GPU has a relative error of 3-5e-7 per 2D transform,
about three times that of a plain float32 FFT. Over the ~26 000 steps of the
target case this error accumulates (roughly linearly) and the float32 scheme
error vs the exact solution exceeds 1e-3 (``docs/progress/phase-2.md``, F1).
This kernel keeps float32 / complex64 arithmetic but reads its twiddle
factors from a table computed in float64 on the host and rounded once.

Algorithm: mixed-radix Stockham autosort FFT (Van Loan, *Computational
Frameworks for the Fast Fourier Transform*, SIAM 1992, §1.7), decimation in
time. One threadgroup transforms one row of length N held in threadgroup
memory (``8 N`` bytes, hence ``N <= MAX_N = 4096``). Radix-4 and radix-2
butterflies are exact (multiplications by ±1, ±i only); prime factors 3 to
``MAX_RADIX`` use a direct DFT of that length with twiddles from the table.

Lengths with prime factors above ``MAX_RADIX`` are split as N = S Q (S: the
small factors, Q: the large ones) and combined by the four-step algorithm;
the length-Q transforms use Bluestein's algorithm
(Bluestein, IEEE Trans. Audio Electroacoust. 18(4), 1970): the DFT becomes a
circular convolution of length M = 2^ceil(log2(2N - 1)) computed with this
kernel; the chirp exp(∓iπ n²/N) (with n² mod 2N in integers) and its spectrum
are computed in float64 on the host. A direct DFT of a large prime length
accumulates more rounding than ``mx.fft`` (e.g. 5.8e-7 at N = 1031) and costs
O(Q²); Bluestein keeps 1.4-1.8e-7 for prime Q. Sizes above ``MAX_N``, and Bluestein
lengths with M > ``MAX_N`` (Q > 2048), fall back to ``mx.fft`` with a ``RuntimeWarning``.

Normalisation: numpy's "backward" convention (``1/N`` on the inverse).
"""

import warnings

import numpy as np

MAX_N = 4096  # 32 KiB of threadgroup memory = 4096 complex64 values
MAX_RADIX = 64  # larger prime factors: Bluestein
_MAX_THREADS = 1024

_kernels = {}
_tables = {}
_chirps = {}


def _radices(n):
    """Factors of ``n`` in the order used by the stages (4 first, then 2, 3, 5, 7, other primes)."""
    out = []
    for r in (4, 2, 3, 5, 7):
        while n % r == 0:
            out.append(r)
            n //= r
    p = 11
    while n > 1:
        while n % p == 0:
            out.append(p)
            n //= p
        p += 2
    return out


def _butterfly(r):
    """Metal code: DFT of length ``r`` of ``a[0..r-1]`` into ``reg[c*r .. c*r+r-1]``."""
    if r == 2:
        return "reg[c * 2] = a[0] + a[1]; reg[c * 2 + 1] = a[0] - a[1];"
    if r == 4:
        # exp(SG i pi/2) = SG i: multiplication by SG*i is exact
        return (
            "float2 t0 = a[0] + a[2], t1 = a[0] - a[2], t2 = a[1] + a[3], t3 = a[1] - a[3];\n"
            "        float2 jt3 = float2(-SG * t3.y, SG * t3.x);\n"
            "        reg[c * 4] = t0 + t2; reg[c * 4 + 1] = t1 + jt3;\n"
            "        reg[c * 4 + 2] = t0 - t2; reg[c * 4 + 3] = t1 - jt3;"
        )
    return f"""for (int p = 0; p < {r}; ++p) {{
          float2 s = a[0];
          for (int q = 1; q < {r}; ++q) {{
            int u = ((p * q) % {r}) * NR;
            float2 w = float2(tw[2 * u], tw[2 * u + 1]);
            s += float2(a[q].x * w.x - a[q].y * w.y, a[q].x * w.y + a[q].y * w.x);
          }}
          reg[c * {r} + p] = s;
        }}"""


def _kernel(n, inverse):
    key = (n, inverse)
    if key in _kernels:
        return _kernels[key]
    import mlx.core as mx

    radices = _radices(n)
    threads = max(32, min(_MAX_THREADS, max(n // r for r in radices)))
    n_reg = max(r * -(-(n // r) // threads) for r in radices)  # values kept per thread
    stages, ns = [], 1
    for r in radices:
        stages.append(f"""
    {{ // radix {r}, sub-transform length {ns}
      const int NR = {n // r};
      int c = 0;
      for (int i = tid; i < NR; i += {threads}) {{
        int k = i % {ns};
        float2 a[{r}];
        a[0] = buf[i];
        for (int q = 1; q < {r}; ++q) {{
          float2 v = buf[i + q * NR];
          int t = q * k * {n // (ns * r)};
          float2 w = float2(tw[2 * t], tw[2 * t + 1]);
          a[q] = (k == 0) ? v : float2(v.x * w.x - v.y * w.y, v.x * w.y + v.y * w.x);
        }}
        {_butterfly(r)}
        ++c;
      }}
      threadgroup_barrier(mem_flags::mem_threadgroup);
      c = 0;
      for (int i = tid; i < NR; i += {threads}) {{
        int d = (i / {ns}) * {ns * r} + i % {ns};
        for (int p = 0; p < {r}; ++p) buf[d + p * {ns}] = reg[c * {r} + p];
        ++c;
      }}
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }}""")
        ns *= r
    source = f"""
    const float SG = {1.0 if inverse else -1.0}f;
    threadgroup float2 buf[{n}];
    float2 reg[{n_reg}];
    const int row = threadgroup_position_in_grid.x;
    const int tid = thread_position_in_threadgroup.x;
    for (int i = tid; i < {n}; i += {threads}) {{
      auto v = x[row * {n} + i];
      buf[i] = float2(v.real, v.imag);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {''.join(stages)}
    for (int i = tid; i < {n}; i += {threads}) {{
      float2 v = buf[i] * scale[0];
      y[row * {n} + i] = complex64_t(v.x, v.y);
    }}
    """
    kern = mx.fast.metal_kernel(
        name=f"kspace_mlx_fft_{n}_{int(inverse)}",
        input_names=["x", "tw", "scale"],
        output_names=["y"],
        source=source,
    )
    _kernels[key] = (kern, threads)
    return _kernels[key]


def _table(n, inverse):
    key = (n, inverse)
    if key not in _tables:
        import mlx.core as mx

        sign = 1 if inverse else -1
        w = np.exp(sign * 2j * np.pi * np.arange(n) / n)  # float64 on the host
        tw = np.stack([w.real, w.imag], axis=-1).astype(np.float32).ravel()
        scale = np.array([1.0 / n if inverse else 1.0], dtype=np.float32)
        _tables[key] = (mx.array(tw), mx.array(scale))
    return _tables[key]


def _split(n):
    """``n = s * q``: ``s`` = product of the prime factors <= MAX_RADIX, ``q`` = the others."""
    q = int(np.prod([r for r in _radices(n) if r > MAX_RADIX], dtype=np.int64))
    return n // q, q


def _bluestein_length(n):
    """Bluestein convolution length M for the large-prime part of ``n`` (0 if there is none)."""
    q = _split(n)[1]
    return 0 if q == 1 else 1 << (2 * q - 2).bit_length()


def _chirp(n, inverse):
    key = (n, inverse)
    if key not in _chirps:
        import mlx.core as mx

        m = 1 << (2 * n - 2).bit_length()
        sign = 1 if inverse else -1
        k = np.arange(n)
        w = np.exp(sign * 1j * np.pi * ((k * k) % (2 * n)) / n)  # float64, exact phase reduction
        b = np.zeros(m, dtype=complex)
        b[:n] = np.conj(w)
        b[m - n + 1 :] = np.conj(w[1:][::-1])
        _chirps[key] = (mx.array(w.astype(np.complex64)), mx.array(np.fft.fft(b).astype(np.complex64)))
    return _chirps[key]


def _bluestein(a, inverse):
    """DFT along the last axis by Bluestein's chirp convolution (length M <= MAX_N)."""
    import mlx.core as mx

    n = a.shape[-1]
    m = 1 << (2 * n - 2).bit_length()
    w, w_spec = _chirp(n, inverse)
    pad = [(0, 0)] * (a.ndim - 1) + [(0, m - n)]
    y = _stockham(_stockham(mx.pad(a * w, pad), False) * w_spec, True)[..., :n] * w
    return y / n if inverse else y


def _stockham(a, inverse):
    """DFT along the last axis with the Stockham kernel (radices <= MAX_RADIX or direct DFT)."""
    import mlx.core as mx

    n = a.shape[-1]
    kern, threads = _kernel(n, inverse)
    tw, scale = _table(n, inverse)
    rows = a.size // n
    (out,) = kern(
        inputs=[a, tw, scale],
        output_shapes=[a.shape],
        output_dtypes=[mx.complex64],
        grid=(rows * threads, 1, 1),
        threadgroup=(threads, 1, 1),
    )
    return out


def fft(a, axis, inverse=False):
    """1D FFT of the MLX array ``a`` along ``axis`` (complex64 result)."""
    import mlx.core as mx

    n = a.shape[axis]
    m = _bluestein_length(n) if n <= MAX_N else 0
    if n > MAX_N or m > MAX_N:
        reason = f"FFT length {n} > {MAX_N}" if n > MAX_N else f"Bluestein length {m} for N = {n} > {MAX_N}"
        warnings.warn(
            f"{reason}: falling back to mx.fft (less accurate on the GPU)", RuntimeWarning, stacklevel=2
        )
        return (mx.fft.ifft if inverse else mx.fft.fft)(a, axis=axis)
    a = a.astype(mx.complex64)
    if n == 1:
        return a
    last = axis in (-1, a.ndim - 1)
    if not last:
        a = mx.swapaxes(a, axis, -1)
    out = _transform(a, inverse)
    return out if last else mx.swapaxes(out, axis, -1)


def _four_step_twiddles(s, q, inverse):
    key = ("T", s, q, inverse)
    if key not in _chirps:
        import mlx.core as mx

        sign = 1 if inverse else -1
        k1, n2 = np.arange(s)[:, None], np.arange(q)[None, :]
        t = np.exp(sign * 2j * np.pi * ((k1 * n2) % (s * q)) / (s * q))  # float64
        _chirps[key] = mx.array(t.astype(np.complex64))
    return _chirps[key]


def _transform(a, inverse):
    """Unnormalised-forward / normalised-inverse DFT along the last axis.

    ``n = s q`` (``_split``): Stockham kernel if ``q = 1``; Bluestein if ``s = 1``;
    otherwise four-step (Bailey, J. Supercomputing 4, 1990): length-``s``
    transforms (Stockham), twiddles exp(∓2πi k1 n2 / n) from float64, then
    length-``q`` transforms (Bluestein), output index k = k1 + s k2. The
    1/n of the inverse is the product of the 1/s and 1/q of the two stages.
    """
    import mlx.core as mx

    n = a.shape[-1]
    s, q = _split(n)
    if q == 1:
        return _stockham(a, inverse)
    if s == 1:
        return _bluestein(a, inverse)
    lead = a.shape[:-1]
    x = a.reshape(*lead, s, q)  # x[n1, n2] = a[q n1 + n2]
    x = mx.swapaxes(_stockham(mx.swapaxes(x, -1, -2), inverse), -1, -2)  # over n1 -> k1
    x = _bluestein(x * _four_step_twiddles(s, q, inverse), inverse)  # over n2 -> k2
    return mx.swapaxes(x, -1, -2).reshape(*lead, n)  # [k2, k1] -> k = k1 + s k2


def fftn(a, axes, inverse=False):
    """FFT over several axes (successive 1D transforms)."""
    for axis in reversed(tuple(axes)):
        a = fft(a, axis, inverse)
    return a
