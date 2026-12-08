/**
 * MFCC mean-over-coefficients, matching training extract_mfcc():
 * np.mean(librosa.feature.mfcc(...), axis=0) → length = n_frames.
 * Parity vs Python librosa is gated by scripts/parity_test.mjs (r ≥ 0.99).
 */

const TARGET_SR = 44100;

export type MfccOpts = {
  nMfcc?: number;
  nFft?: number;
  hopLength?: number;
  nMels?: number;
  offsetSec?: number;
  durationSec?: number;
};

function resampleLinear(samples: Float32Array, fromRate: number, toRate: number): Float32Array {
  if (fromRate === toRate) return samples;
  const outLen = Math.max(1, Math.round((samples.length * toRate) / fromRate));
  const out = new Float32Array(outLen);
  const ratio = samples.length / outLen;
  for (let i = 0; i < outLen; i++) {
    const src = i * ratio;
    const left = Math.floor(src);
    const frac = src - left;
    const a = samples[left] ?? 0;
    const b = samples[left + 1] ?? a;
    out[i] = a + (b - a) * frac;
  }
  return out;
}

function hann(n: number): Float32Array {
  const w = new Float32Array(n);
  if (n === 1) {
    w[0] = 1;
    return w;
  }
  for (let i = 0; i < n; i++) w[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (n - 1));
  return w;
}

function reflectPad(samples: Float32Array, pad: number): Float32Array {
  const out = new Float32Array(samples.length + pad * 2);
  out.set(samples, pad);
  for (let i = 0; i < pad; i++) {
    const src = Math.min(samples.length - 1, i + 1);
    out[pad - 1 - i] = samples[src] ?? 0;
    const right = Math.max(0, samples.length - 2 - i);
    out[pad + samples.length + i] = samples[right] ?? 0;
  }
  return out;
}

function fft(real: Float32Array, imag: Float32Array) {
  const n = real.length;
  let j = 0;
  for (let i = 0; i < n; i++) {
    if (i < j) {
      const tr = real[j]!;
      const ti = imag[j]!;
      real[j] = real[i]!;
      imag[j] = imag[i]!;
      real[i] = tr;
      imag[i] = ti;
    }
    let m = n >> 1;
    while (m >= 1 && j >= m) {
      j -= m;
      m >>= 1;
    }
    j += m;
  }
  for (let size = 2; size <= n; size <<= 1) {
    const half = size >> 1;
    const step = (2 * Math.PI) / size;
    for (let i = 0; i < n; i += size) {
      for (let k = 0; k < half; k++) {
        const evenR = real[i + k]!;
        const evenI = imag[i + k]!;
        const oddR = real[i + k + half]!;
        const oddI = imag[i + k + half]!;
        const angle = -step * k;
        const wr = Math.cos(angle);
        const wi = Math.sin(angle);
        const tr = wr * oddR - wi * oddI;
        const ti = wr * oddI + wi * oddR;
        real[i + k] = evenR + tr;
        imag[i + k] = evenI + ti;
        real[i + k + half] = evenR - tr;
        imag[i + k + half] = evenI - ti;
      }
    }
  }
}

function hzToMel(hz: number): number {
  return 2595 * Math.log10(1 + hz / 700);
}

function melToHz(mel: number): number {
  return 700 * (10 ** (mel / 2595) - 1);
}

function melFilterbank(nMels: number, nFft: number, sr: number): number[][] {
  const fmin = 0;
  const fmax = sr / 2;
  const nFreqs = Math.floor(nFft / 2) + 1;
  const mels = new Float32Array(nMels + 2);
  const minMel = hzToMel(fmin);
  const maxMel = hzToMel(fmax);
  for (let i = 0; i < mels.length; i++) {
    mels[i] = melToHz(minMel + ((maxMel - minMel) * i) / (nMels + 1));
  }
  const bins = Array.from(mels, (hz) => Math.floor(((nFft + 1) * hz) / sr));
  const filters: number[][] = [];
  for (let m = 1; m <= nMels; m++) {
    const row = new Array<number>(nFreqs).fill(0);
    const left = bins[m - 1] ?? 0;
    const center = bins[m] ?? 0;
    const right = bins[m + 1] ?? 0;
    for (let k = left; k < center; k++) {
      if (k >= 0 && k < nFreqs && center !== left) row[k] = (k - left) / (center - left);
    }
    for (let k = center; k < right; k++) {
      if (k >= 0 && k < nFreqs && right !== center) row[k] = (right - k) / (right - center);
    }
    // Slaney-style peak normalization
    const enorm = 2 / (melToHz(hzToMel(fmin) + ((maxMel - minMel) * (m + 1)) / (nMels + 1)) - melToHz(hzToMel(fmin) + ((maxMel - minMel) * (m - 1)) / (nMels + 1)));
    for (let k = 0; k < nFreqs; k++) row[k] *= enorm;
    filters.push(row);
  }
  return filters;
}

function dctIIOrtho(spectrum: number[], nMfcc: number): number[] {
  const n = spectrum.length;
  const out = new Array<number>(nMfcc).fill(0);
  const scale0 = Math.sqrt(1 / n);
  const scale = Math.sqrt(2 / n);
  for (let k = 0; k < nMfcc; k++) {
    let sum = 0;
    for (let i = 0; i < n; i++) {
      sum += (spectrum[i] ?? 0) * Math.cos((Math.PI * k * (2 * i + 1)) / (2 * n));
    }
    out[k] = sum * (k === 0 ? scale0 : scale);
  }
  return out;
}

function nextPow2(n: number): number {
  let p = 1;
  while (p < n) p <<= 1;
  return p;
}

export function extractMfccMeanOverCoeffs(
  samples: Float32Array,
  sampleRate: number,
  opts: MfccOpts = {},
): number[] {
  const nMfcc = opts.nMfcc ?? 13;
  const nFft = opts.nFft ?? 2048;
  const hop = opts.hopLength ?? 512;
  const nMels = opts.nMels ?? 128;
  const offsetSec = opts.offsetSec ?? 0;
  let y = resampleLinear(samples, sampleRate, TARGET_SR);
  const start = Math.floor(offsetSec * TARGET_SR);
  const durationSec = opts.durationSec;
  const end = durationSec == null ? y.length : start + Math.floor(durationSec * TARGET_SR);
  const clip = new Float32Array(Math.max(0, end - start));
  for (let i = 0; i < clip.length; i++) clip[i] = y[start + i] ?? 0;

  const pad = Math.floor(nFft / 2);
  const padded = reflectPad(clip, pad);
  const window = hann(nFft);
  const nFrames = 1 + Math.floor((padded.length - nFft) / hop);
  const filters = melFilterbank(nMels, nFft, TARGET_SR);
  const fftSize = nextPow2(nFft);
  const frames: number[][] = [];

  for (let f = 0; f < nFrames; f++) {
    const offset = f * hop;
    const re = new Float32Array(fftSize);
    const im = new Float32Array(fftSize);
    for (let i = 0; i < nFft; i++) re[i] = (padded[offset + i] ?? 0) * (window[i] ?? 0);
    fft(re, im);
    const nFreqs = Math.floor(nFft / 2) + 1;
    const power = new Array<number>(nFreqs);
    for (let k = 0; k < nFreqs; k++) {
      const r = re[k] ?? 0;
      const i = im[k] ?? 0;
      power[k] = (r * r + i * i) / nFft;
    }
    const mels = filters.map((row) => {
      let sum = 0;
      for (let k = 0; k < nFreqs; k++) sum += (row[k] ?? 0) * (power[k] ?? 0);
      return Math.log10(Math.max(sum, 1e-10));
    });
    frames.push(dctIIOrtho(mels, nMfcc));
  }

  const means = new Array<number>(nFrames).fill(0);
  for (let t = 0; t < nFrames; t++) {
    let sum = 0;
    const coeffs = frames[t] ?? [];
    for (let c = 0; c < nMfcc; c++) sum += coeffs[c] ?? 0;
    means[t] = nMfcc === 0 ? 0 : sum / nMfcc;
  }
  return means;
}

export function padOrTrim(features: number[], requiredLength: number): number[] {
  if (features.length >= requiredLength) return features.slice(0, requiredLength);
  return [...features, ...new Array(requiredLength - features.length).fill(0)];
}
