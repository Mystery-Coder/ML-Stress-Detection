function writeAscii(view: DataView, offset: number, text: string) {
  for (let i = 0; i < text.length; i++) view.setUint8(offset + i, text.charCodeAt(i));
}

export function encodeWavPCM16(samples: Float32Array, sampleRate: number): ArrayBuffer {
  const dataBytes = samples.length * 2;
  const buffer = new ArrayBuffer(44 + dataBytes);
  const view = new DataView(buffer);
  writeAscii(view, 0, "RIFF");
  view.setUint32(4, 36 + dataBytes, true);
  writeAscii(view, 8, "WAVE");
  writeAscii(view, 12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeAscii(view, 36, "data");
  view.setUint32(40, dataBytes, true);
  let offset = 44;
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i] ?? 0));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    offset += 2;
  }
  return buffer;
}

function mixdown(interleaved: Float32Array, channels: number): Float32Array {
  if (channels === 1) return interleaved;
  const frames = Math.floor(interleaved.length / channels);
  const mono = new Float32Array(frames);
  for (let i = 0; i < frames; i++) {
    let sum = 0;
    for (let c = 0; c < channels; c++) sum += interleaved[i * channels + c] ?? 0;
    mono[i] = sum / channels;
  }
  return mono;
}

export function decodeWavPCM16(buf: ArrayBuffer): {
  samples: Float32Array;
  sampleRate: number;
  channels: number;
} {
  const view = new DataView(buf);
  if (view.byteLength < 44) throw new Error("WAV too short");
  const channels = view.getUint16(22, true);
  const sampleRate = view.getUint32(24, true);
  const bits = view.getUint16(34, true);
  let offset = 12;
  let dataOffset = 44;
  let dataSize = view.byteLength - 44;
  while (offset + 8 <= view.byteLength) {
    const id =
      String.fromCharCode(view.getUint8(offset)) +
      String.fromCharCode(view.getUint8(offset + 1)) +
      String.fromCharCode(view.getUint8(offset + 2)) +
      String.fromCharCode(view.getUint8(offset + 3));
    const size = view.getUint32(offset + 4, true);
    if (id === "data") {
      dataOffset = offset + 8;
      dataSize = size;
      break;
    }
    offset += 8 + size;
  }
  if (bits !== 16) throw new Error(`Unsupported WAV bit depth: ${bits}`);
  const frameCount = Math.floor(dataSize / (2 * channels));
  const interleaved = new Float32Array(frameCount * channels);
  for (let i = 0; i < frameCount * channels; i++) {
    const sample = view.getInt16(dataOffset + i * 2, true);
    interleaved[i] = sample < 0 ? sample / 0x8000 : sample / 0x7fff;
  }
  return { samples: mixdown(interleaved, channels), sampleRate, channels };
}

export function audioBufferToWavBlob(buffer: AudioBuffer): Blob {
  const frames = buffer.length;
  const channels = buffer.numberOfChannels;
  const mixed = new Float32Array(frames);
  for (let i = 0; i < frames; i++) {
    let sum = 0;
    for (let c = 0; c < channels; c++) sum += buffer.getChannelData(c)[i] ?? 0;
    mixed[i] = sum / channels;
  }
  return new Blob([encodeWavPCM16(mixed, buffer.sampleRate)], { type: "audio/wav" });
}
