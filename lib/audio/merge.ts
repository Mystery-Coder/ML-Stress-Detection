import { audioBufferToWavBlob } from "./wav";

function decodingContext(): OfflineAudioContext {
  return new OfflineAudioContext(1, 1, 44100);
}

export async function decodeBlob(
  blob: Blob,
  ctx: OfflineAudioContext = decodingContext(),
): Promise<AudioBuffer> {
  const data = await blob.arrayBuffer();
  return ctx.decodeAudioData(data.slice(0));
}

function downmix(buffer: AudioBuffer): Float32Array {
  const frames = buffer.length;
  const channels = buffer.numberOfChannels;
  const out = new Float32Array(frames);
  for (let i = 0; i < frames; i++) {
    let sum = 0;
    for (let c = 0; c < channels; c++) sum += buffer.getChannelData(c)[i] ?? 0;
    out[i] = sum / channels;
  }
  return out;
}

export async function mergeAudioBuffers(
  buffers: AudioBuffer[],
  targetSampleRate = 44100,
): Promise<AudioBuffer> {
  if (buffers.length === 0) throw new Error("No audio buffers to merge");
  const lengths = buffers.map((buffer) =>
    Math.ceil((buffer.length / buffer.sampleRate) * targetSampleRate),
  );
  const total = Math.max(lengths.reduce((sum, n) => sum + n, 0), 1);
  const offline = new OfflineAudioContext(1, total, targetSampleRate);
  const merged = offline.createBuffer(1, total, targetSampleRate);
  const dest = merged.getChannelData(0);
  let cursor = 0;
  buffers.forEach((buffer, i) => {
    const mono = downmix(buffer);
    const outLen = lengths[i] ?? 0;
    for (let s = 0; s < outLen; s++) {
      const srcIndex = (s * buffer.sampleRate) / targetSampleRate;
      const left = Math.floor(srcIndex);
      const frac = srcIndex - left;
      const a = mono[left] ?? 0;
      const b = mono[left + 1] ?? a;
      dest[cursor + s] = a + (b - a) * frac;
    }
    cursor += outLen;
  });
  return merged;
}

export async function mergeBlobsToWav(
  blobs: Blob[],
  onProgress?: (done: number, total: number) => void,
): Promise<Blob> {
  const ctx = decodingContext();
  const buffers: AudioBuffer[] = [];
  for (let i = 0; i < blobs.length; i++) {
    const blob = blobs[i];
    if (!blob) continue;
    buffers.push(await decodeBlob(blob, ctx));
    onProgress?.(i + 1, blobs.length);
  }
  const merged = await mergeAudioBuffers(buffers, 44100);
  return audioBufferToWavBlob(merged);
}
