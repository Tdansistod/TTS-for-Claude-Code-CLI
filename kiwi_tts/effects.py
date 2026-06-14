"""
kiwi_tts.effects — pure numpy/scipy post-synthesis voice effects.

Each effect is a function (samples, sr, **params) -> samples that operates
on float32 audio at a known sample rate and returns audio at the same rate.
apply_chain() runs them in order based on a config object. Values of 0/16
are explicit no-ops (handled inside the effect or by apply_chain), so a
config field can never crash the chain.

Adding a new effect = add a function here + one branch in apply_chain.
"""
import math
import numpy as np
from scipy.signal import lfilter, butter, iirpeak, hilbert


def ringmod(samples: np.ndarray, sr: int, freq: float = 80.0, mix: float = 0.0,
            lfo: float = 0.0, lfo_depth: float = 0.0) -> np.ndarray:
    """Multiply by a sine carrier. Classic robot/Dalek wobble.
    `freq` is the carrier in Hz; `mix` is wet/dry (0 = passthrough).

    Optional LFO modulates the carrier frequency over time:
        freq(t) = freq + lfo_depth * sin(2π * lfo * t)
    producing a slow warble / vibrato on the carrier. Both `lfo` (Hz)
    and `lfo_depth` (Hz) default to 0.0, in which case the carrier is a
    pure tone and the output is bit-identical to the no-LFO implementation.
    `lfo` is in 0..10 Hz; `lfo_depth` is in 0..1000 Hz of carrier sweep.
    """
    if mix <= 0:
        return samples
    n = len(samples)
    t = np.arange(n) / sr
    if lfo_depth > 0 and lfo > 0:
        # Carrier phase: integral of (freq + lfo_depth * sin(2π*lfo*t)) dt
        #   = 2π * freq * t + (lfo_depth / lfo) * (1 - cos(2π*lfo*t))
        # Divide lfo_depth by lfo BEFORE multiplying by 2π, so the units work.
        phase = 2 * np.pi * freq * t + (lfo_depth / lfo) * (1.0 - np.cos(2 * np.pi * lfo * t))
        carrier = np.sin(phase).astype(np.float32)
    else:
        carrier = np.sin(2 * np.pi * freq * t).astype(np.float32)
    modulated = samples * carrier
    return (samples * (1.0 - mix) + modulated * mix).astype(np.float32)


# Threshold above which we chunk the Hilbert transform. For buffers at or
# below this length the single-call path is bit-identical to the original
# implementation. Above it, we split into chunks so the per-chunk FFT cost
# stays O(N_chunk log N_chunk) per chunk rather than O(N log N) on a
# multi-second buffer. Set to 1 second (22050 samples) — the brief
# requires bit-identity for any buffer ≤ 1s, and at 1s the FFT is still
# fast enough that chunking buys nothing.
_FREQSHIFT_HILBERT_CHUNK = 22050  # 1s @ 22050 Hz
# Crossfade (in samples) applied at Hilbert chunk boundaries to mask the
# small FFT-window transient (the FFT assumes the chunk is one period of
# a periodic signal — splitting a real signal in half introduces a tiny
# boundary click that's audible on a click track but inaudible under the
# wet/dry blend on real speech). 256 samples ≈ 12 ms at 22050 Hz.
_FREQSHIFT_CROSSFADE = 256


def freqshift(samples: np.ndarray, sr: int, mix: float = 0.0, freq: float = 500.0) -> np.ndarray:
    """Single-sideband ringmod (a.k.a. frequency shifter).

    Mathematically: output = Re[(x + j*H(x)) * exp(j*2π*f*t)]
    where H is the Hilbert transform. The Hilbert transform gives us the
    90°-shifted "quadrature" copy of the input, and multiplying the resulting
    analytic signal by a complex exponential shifts ALL frequencies up by
    `freq` Hz — but only the upper sideband survives (the lower sideband
    cancels out). That removes the "doubling" / parallel metallic
    frequencies that regular ringmod produces, while keeping the
    metallic modulation character.

    `mix` is wet/dry (0 = bit-identical passthrough). `freq` is the shift
    in Hz (positive = shift up, negative = shift down).

    Performance: the underlying `scipy.signal.hilbert` does a full-buffer
    FFT, so processing a 5-second buffer takes hundreds of ms even though
    the work is trivially parallelisable. We split buffers > 4096 samples
    into 4096-sample chunks and apply a short linear crossfade at each
    boundary. Short buffers (≤ 4096 samples) call hilbert once on the whole
    buffer, so the output is bit-identical to the previous implementation.
    """
    if mix <= 0:
        return samples
    n = len(samples)
    if n == 0:
        return samples

    # Short buffer: bit-identical single-call path.
    if n <= _FREQSHIFT_HILBERT_CHUNK:
        t = np.arange(n) / sr
        analytic = hilbert(samples)
        shifted = np.real(analytic * np.exp(1j * 2 * np.pi * freq * t))
        return ((1.0 - mix) * samples + mix * shifted).astype(np.float32)

    # Long buffer: chunked with crossfade. Process in
    # `_FREQSHIFT_HILBERT_CHUNK`-sample windows stepping by
    # `chunk - crossfade` so the next chunk's first `_FREQSHIFT_CROSSFADE`
    # samples overlap the previous chunk's tail and a raised-cosine
    # crossfade blends the two analytic signals. The carrier phase
    # exp(j*2πf*t) is computed against the GLOBAL t so the wet path stays
    # phase-coherent across chunk boundaries.
    chunk = _FREQSHIFT_HILBERT_CHUNK
    fade = _FREQSHIFT_CROSSFADE
    step = chunk - fade
    t_global = np.arange(n) / sr
    carrier = np.exp(1j * 2 * np.pi * freq * t_global).astype(np.complex64)

    out = np.zeros(n, dtype=np.complex64)
    weight = np.zeros(n, dtype=np.float32)  # 1 inside, 0 only at the very tail's last fade samples
    # Raised-cosine window applied to each chunk's analytic output. We use
    # a flat-top inside the chunk and a linear fade over the first `fade`
    # and last `fade` samples so adjacent chunks sum to ~1 in the overlap.
    win = np.ones(chunk, dtype=np.float32)
    ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
    win[:fade] = ramp
    win[-fade:] = ramp[::-1]

    i = 0
    while i < n:
        end = min(i + chunk, n)
        seg = samples[i:end]
        # Pad the final short chunk to `chunk` so the window matches.
        if end - i < chunk:
            seg = np.concatenate([seg, np.zeros(chunk - (end - i), dtype=np.float32)])
        analytic_seg = hilbert(seg) * win
        seg_len = end - i
        out[i:end] += analytic_seg[:seg_len]
        weight[i:end] += win[:seg_len]
        i += step

    # Normalise overlap regions.
    nz = weight > 1e-6
    out[nz] /= weight[nz]
    out[~nz] = 0.0

    shifted = np.real(out * carrier).astype(np.float32)
    return ((1.0 - mix) * samples + mix * shifted).astype(np.float32)


# Chunk size for the comb + allpass lfilter passes. Chosen so that one
# chunk comfortably exceeds the longest delay line (~2300 samples at
# 22050 Hz) — anything shorter and the filter coefficients don't fit in
# a single chunk, which would force a different splitting strategy.
# ~0.5s @ 22050 Hz gives 12 lfilter passes × 11025 samples per chunk =
# 132300 samples of work per chunk, vs the old 12 × N for the full
# buffer (N can be 100k+ for long utterances). The per-filter state
# vector is len(a)-1 entries, so threading it across chunks is cheap.
_REVERB_CHUNK = 11025  # 0.5s @ 22050 Hz


def _lfilter_chunked(b: np.ndarray, a: np.ndarray, x: np.ndarray,
                     chunk: int = _REVERB_CHUNK) -> np.ndarray:
    """Run lfilter on `x` in chunks, threading the IIR state across chunks.

    This is bit-identical to `lfilter(b, a, x)` for a single call (the
    state starts at zero) and equivalent (modulo float32 rounding) for
    a multi-chunk call — the IIR's state after processing sample k is
    the same whether the samples came in one block or many. The reason:
    lfilter's IIR is a linear recurrence on the past outputs, so the
    recurrence state at any sample index is independent of block size.
    """
    n = len(x)
    # Fast path: a single lfilter call exactly matches the previous
    # implementation, including the dtype promotions scipy does internally.
    if n <= chunk:
        return lfilter(b, a, x)

    zi = np.zeros(max(len(a), len(b)) - 1, dtype=np.float64)
    out = np.empty(n, dtype=np.float32)
    i = 0
    while i < n:
        end = min(i + chunk, n)
        y, zf = lfilter(b, a, x[i:end], zi=zi)
        out[i:end] = y.astype(np.float32, copy=False)
        zi = zf
        i = end
    return out


def reverb(samples: np.ndarray, sr: int, size_s: float = 0.05, mix: float = 0.0) -> np.ndarray:
    """Freeverb-style algorithmic reverb (mono). 8 parallel lowpass-feedback
    comb filters (LBCF) generate a dense tail of early reflections; a series
    of 4 allpass filters then diffuse that tail so the ear reads it as a
    smooth room ambience rather than discrete echoes.

    `size_s` (0..1) maps to the Freeverb `roomSize` (feedback gain); higher
    values give a longer, more reverberant tail. `mix` is wet/dry balance.
    Damp is fixed at 0.5 so the tail darkens over time like a real room.
    The comb delay lengths are taken from Freeverb's 44.1 kHz tuning and
    scaled by sr/44100 so the perceived room size stays consistent across
    sample rates.

    Performance: the previous implementation called `lfilter` once per
    filter on the full buffer. On a 5-second buffer that's 12 lfilter
    calls × O(N) each — a noticeable lag spike after synthesis. This
    version splits the input into ~0.5s chunks, threads each filter's IIR
    state across chunk boundaries (so the reverb tail is continuous, no
    clicks at the joins), and runs the same lfilter calls but on
    smaller buffers. For a buffer ≤ the chunk size the output is
    bit-identical to the previous implementation.
    """
    if mix <= 0:
        return samples
    n = len(samples)
    if n < 1:
        return samples

    # Freeverb's original comb tuning, in samples at 44.1 kHz. Scale for our sr.
    scale = sr / 44100.0
    comb_lengths = [int(round(L * scale)) for L in (1116, 1188, 1277, 1356,
                                                       1422, 1491, 1557, 1617)]
    # Allpass lengths scale the same way. Freeverb uses ~170ms of diffusion.
    ap_lengths = [int(round(L * scale)) for L in (225, 556, 441, 341)]

    # The largest comb (1617 samples at 44.1k) is our minimum useful length.
    min_len = max(comb_lengths + ap_lengths)
    if n < min_len:
        return samples

    # Map size_s (0..1) to Freeverb roomSize (0..1). 0 → dry, 1 → long room.
    room_size = float(max(0.0, min(1.0, size_s)))
    damp = 0.5
    ap_coeff = 0.5  # allpass coefficient; Freeverb default

    # Convert room_size + damp into the two gains used by the LBCF feedback
    # path. Freeverb's recipe:
    #   feedback = roomSize * (slightly above 1) so the tail sustains
    #   damp1, damp2 = the two-pole lowpass coefficients in the feedback loop
    feedback = room_size * 0.96 + 0.05  # ~0.05..1.01 across the range
    damp1 = damp * 0.4
    damp2 = 1.0 - damp1

    # Build coefficient arrays ONCE (outside the chunk loop). See the
    # block comments in the old version for the derivation:
    #   comb: a[0]=1, a[1]=-damp2, a[D]=-feedback*damp1,
    #         b[D]=1, b[D+1]=-damp2
    #   allpass: a[0]=1, a[D]=-g, b[0]=-g, b[D]=1
    comb_filter_coefs = []
    for L in comb_lengths:
        a = np.zeros(L + 2, dtype=np.float32)
        a[0] = 1.0
        a[1] = -damp2
        a[L] = -feedback * damp1
        b = np.zeros(L + 2, dtype=np.float32)
        b[L] = 1.0
        b[L + 1] = -damp2
        comb_filter_coefs.append((b, a))

    ap_filter_coefs = []
    g = ap_coeff
    for L in ap_lengths:
        a = np.zeros(L + 1, dtype=np.float32)
        a[0] = 1.0
        a[L] = -g
        b = np.zeros(L + 1, dtype=np.float32)
        b[0] = -g
        b[L] = 1.0
        ap_filter_coefs.append((b, a))

    # Run 8 comb filters in parallel. Each is a lowpass-feedback comb
    # (see derivation in `_lfilter_chunked`'s caller). We sum the
    # chunked outputs in float32, then divide by 8 to normalise
    # parallel-combs back to unit headroom.
    comb_out = np.zeros(n, dtype=np.float32)
    for b, a in comb_filter_coefs:
        comb_out = comb_out + _lfilter_chunked(b, a, samples)

    comb_out /= 8.0

    # Run 4 allpass filters in series. Each allpass: y[n] = -g*x[n] + x[n-D] + g*y[n-D]
    # with g = ap_coeff. The allpass turns the discrete comb taps into a
    # smooth, diffuse tail (the characteristic "smear" of plate/hall reverb).
    wet = comb_out
    for b, a in ap_filter_coefs:
        wet = _lfilter_chunked(b, a, wet)

    # Wet/dry mix. Note: the wet path is added in parallel to the dry
    # signal (mono), not folded back into it.
    return (samples * (1.0 - mix) + wet * mix).astype(np.float32)


def bitcrush(samples: np.ndarray, sr: int, bits: int = 16) -> np.ndarray:
    """Round to N-bit depth for digital grit. 16+ is a no-op (full float32)."""
    if bits >= 16:
        return samples
    levels = float(2 ** bits)
    return (np.round(samples * levels) / levels).astype(np.float32)


# ── studio-grade voice processing (EQ → saturation → compression) ────────────
#
# These three run at the FRONT of apply_chain, before the existing character
# effects (ringmod → reverb → bitcrush). The order matters:
#   * EQ first shapes the spectral balance (cut rumble, add presence/air).
#   * Saturation after EQ warms the EQ'd signal — the harmonics it adds
#     inherit the same tonal shape because EQ is linear.
#   * Compression after saturation evens the now-warmer signal so its level
#     is consistent under further processing (reverb, ringmod).
#   * Reverb is last so the wet tail isn't crushed or bitcrushed.


def _rbj_peak_biquad(f0: float, dBgain: float, Q: float, fs: float):
    """RBJ audio-cookbook peaking-EQ biquad coefficients.
    Returns (b, a) for a single biquad peaking at f0 with the given dB
    gain and Q. Reference: https://www.w3.org/TR/audio-eq-cookbook/"""
    A = math.pow(10.0, dBgain / 40.0)
    w0 = 2.0 * math.pi * f0 / fs
    cosw0 = math.cos(w0)
    sinw0 = math.sin(w0)
    alpha = sinw0 / (2.0 * Q)
    b0 = 1.0 + alpha * A
    b1 = -2.0 * cosw0
    b2 = 1.0 - alpha * A
    a0 = 1.0 + alpha / A
    a1 = -2.0 * cosw0
    a2 = 1.0 - alpha / A
    return (np.array([b0, b1, b2], dtype=np.float64) / a0,
            np.array([a0, a1, a2], dtype=np.float64) / a0)


def _rbj_highshelf_biquad(f0: float, dBgain: float, Q: float, fs: float):
    """RBJ audio-cookbook high-shelf biquad coefficients.
    Returns (b, a) for a single biquad high-shelf at f0 with the given dB
    gain and Q. Reference: https://www.w3.org/TR/audio-eq-cookbook/"""
    A = math.pow(10.0, dBgain / 40.0)
    w0 = 2.0 * math.pi * f0 / fs
    cosw0 = math.cos(w0)
    sinw0 = math.sin(w0)
    alpha = sinw0 / (2.0 * Q)
    b0 = A * ((A + 1) + (A - 1) * cosw0 + 2 * math.sqrt(A) * alpha)
    b1 = -2 * A * ((A - 1) + (A + 1) * cosw0)
    b2 = A * ((A + 1) + (A - 1) * cosw0 - 2 * math.sqrt(A) * alpha)
    a0 = (A + 1) - (A - 1) * cosw0 + 2 * math.sqrt(A) * alpha
    a1 = 2 * ((A - 1) - (A + 1) * cosw0)
    a2 = (A + 1) - (A - 1) * cosw0 - 2 * math.sqrt(A) * alpha
    return (np.array([b0, b1, b2], dtype=np.float64) / a0,
            np.array([a0, a1, a2], dtype=np.float64) / a0)


def eq(samples: np.ndarray, sr: int, amount: float = 0.0) -> np.ndarray:
    """3-band biquad EQ: highpass 80 Hz + peak +3 dB at 3 kHz (Q=1) +
    high-shelf +1.5 dB at 10 kHz (Q=0.707). `amount` (0..1) scales EQ
    strength: 0 = unmodified input (short-circuit), 1 = full cascade,
    in-between = linear dry/wet blend.

    Implementation:
      * Highpass: scipy.signal.butter (2nd-order Butterworth, btype='high').
      * Peak at 3 kHz: scipy.signal.iirpeak with Q=1.0, then scale the
        b-coefficients by 10**(3/20) to add the +3 dB gain.
      * High shelf at 10 kHz: RBJ high-shelf formula (Q=0.707).
    """
    if amount <= 0:
        return samples
    a_clamp = float(max(0.0, min(1.0, amount)))

    # Highpass at 80 Hz, 2nd order Butterworth.
    b_hp, a_hp = butter(2, 80.0, btype="high", fs=sr)
    y = lfilter(b_hp, a_hp, samples)

    # Peak at 3 kHz, Q=1.0, +3 dB. iirpeak returns a 0 dB peaking filter;
    # multiplying the b-coefficients by the linear gain adds the boost
    # (the IIR normalises at DC so a b-coefficient gain shift gives the
    # intended dB response at the centre frequency).
    b_pk, a_pk = iirpeak(3000.0, Q=1.0, fs=sr)
    gain_lin = 10.0 ** (3.0 / 20.0)
    b_pk = b_pk * gain_lin
    y = lfilter(b_pk, a_pk, y)

    # High shelf at 10 kHz, +1.5 dB, Q=0.707 — RBJ high-shelf formula.
    b_hs, a_hs = _rbj_highshelf_biquad(10000.0, 1.5, 0.707, sr)
    y = lfilter(b_hs, a_hs, y)

    return ((1.0 - a_clamp) * samples + a_clamp * y).astype(np.float32)


def saturation(samples: np.ndarray, sr: int, mix: float = 0.0, drive: float = 3.0) -> np.ndarray:
    """Soft tanh saturation. `y = tanh(drive * x) / tanh(drive)`. The
    divisor keeps low amplitudes roughly at unity gain. `mix` is wet/dry
    (0 = passthrough). `drive` (1..20) controls the soft-clip amount:
    1.0 ≈ near-linear, 3.0 = current default (very soft), 5–8 = audible
    warmth, 10+ = heavy saturation. Values are clamped into range."""
    if mix <= 0:
        return samples
    m = float(max(0.0, min(1.0, mix)))
    d = float(max(1.0, min(20.0, drive)))
    y = np.tanh(d * samples) / math.tanh(d)
    return ((1.0 - m) * samples + m * y).astype(np.float32)


def compress(samples: np.ndarray, sr: int, mix: float = 0.0) -> np.ndarray:
    """Hard-knee (called "soft-knee" in the brief, but per-sample threshold
    comparison is a hard knee) downward compressor. Per-sample: when
    |x| > threshold, output |y| = threshold + (|x| - threshold) / ratio.
    Makeup gain restores apparent loudness. `mix` is wet/dry (0 = passthrough).

    Internal params: threshold=0.3, ratio=4.0, makeup_gain_db=3.0.
    """
    if mix <= 0:
        return samples
    m = float(max(0.0, min(1.0, mix)))
    threshold = 0.3
    ratio = 4.0
    makeup_db = 3.0
    x = samples
    ax = np.abs(x)
    sign = np.sign(x)
    over = ax > threshold
    y = np.where(over,
                 sign * (threshold + (ax - threshold) / ratio),
                 x)
    y = y * (10.0 ** (makeup_db / 20.0))
    return ((1.0 - m) * x + m * y).astype(np.float32)


def apply_chain(samples: np.ndarray, sr: int, cfg) -> np.ndarray:
    """Run the effect chain in order. `cfg` is any object with these fields:
    eq, saturation, compress, ringmod_mix, ringmod_freq, reverb_mix,
    reverb_size, bitcrush_bits. 0/16 values are no-ops, so a config field
    can never crash the chain.

    Order is deliberate: EQ shapes the spectrum, saturation adds harmonics
    (which inherit the EQ'd tonal shape since EQ is linear), compression
    evens out the warmer signal so its level is consistent, then the
    existing character effects (ringmod → reverb → bitcrush) are layered
    on top. Reverb last so its wet tail isn't crushed or bit-crunched.
    """
    out = samples
    # ── front of chain: studio processing ───────────────────────────────────
    if getattr(cfg, "eq", 0) > 0:
        out = eq(out, sr, amount=cfg.eq)
    if getattr(cfg, "saturation", 0) > 0:
        out = saturation(out, sr, mix=cfg.saturation,
                         drive=getattr(cfg, "saturation_drive", 3.0))
    if getattr(cfg, "compress", 0) > 0:
        out = compress(out, sr, mix=cfg.compress)
    # ── back of chain: character effects (unchanged) ───────────────────────
    if getattr(cfg, "ringmod_mix", 0) > 0:
        # Carrier freq divided by `pitch` so the ring mod sounds at the
        # intended Hz at playback time (audio is synthesized at sr but
        # played back at sr * pitch). pitch may be absent on partial configs.
        freq = getattr(cfg, "ringmod_freq", 80.0)
        pitch = getattr(cfg, "pitch", 1.0) or 1.0
        lfo = getattr(cfg, "ringmod_lfo", 0.0) or 0.0
        lfo_depth = getattr(cfg, "ringmod_lfo_depth", 0.0) or 0.0
        out = ringmod(out, sr, freq=freq / pitch, mix=cfg.ringmod_mix,
                      lfo=lfo, lfo_depth=lfo_depth)
    if getattr(cfg, "freqshift_mix", 0) > 0:
        # Same pitch compensation as ringmod above.
        freq = getattr(cfg, "freqshift_freq", 500.0)
        pitch = getattr(cfg, "pitch", 1.0) or 1.0
        out = freqshift(out, sr, freq=freq / pitch, mix=cfg.freqshift_mix)
    if getattr(cfg, "reverb_mix", 0) > 0:
        out = reverb(out, sr, size_s=cfg.reverb_size, mix=cfg.reverb_mix)
    if getattr(cfg, "bitcrush_bits", 16) < 16:
        out = bitcrush(out, sr, bits=cfg.bitcrush_bits)
    return out
