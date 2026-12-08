import { decodeWavPCM16 } from "./wav";

export type Chunk = {
  index: number;
  samples: Float32Array;
  sampleRate: number;
};

export function splitWavByDuration(wav: ArrayBuffer, durationSec: number): Chunk[] {
  const { samples, sampleRate } = decodeWavPCM16(wav);
  const window = Math.max(1, Math.floor(durationSec * sampleRate));
  const chunks: Chunk[] = [];
  for (let start = 0, index = 0; start < samples.length; start += window, index++) {
    chunks.push({
      index,
      samples: samples.subarray(start, Math.min(start + window, samples.length)),
      sampleRate,
    });
  }
  return chunks;
}
