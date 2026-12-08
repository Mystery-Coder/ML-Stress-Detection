import { readFile } from "node:fs/promises";
import path from "node:path";
import labels from "./labels.json";

export type LayersModel = {
  predict: (x: unknown) => { data: () => Promise<ArrayLike<number>> };
};

let cached: { emotion: LayersModel; depression: LayersModel } | null = null;

type ModelJson = {
  modelTopology: unknown;
  format?: string;
  generatedBy?: string;
  convertedBy?: string;
  weightsManifest: { paths: string[]; weights: unknown[] }[];
};

async function loadTf() {
  try {
    const spec = "@tensorflow/tfjs-node";
    return await import(spec);
  } catch {
    return await import("@tensorflow/tfjs");
  }
}

async function loadFromDir(dir: string): Promise<LayersModel> {
  const tf = await loadTf();
  const jsonPath = path.join(dir, "model.json");
  try {
    return (await tf.loadLayersModel(`file://${jsonPath}`)) as unknown as LayersModel;
  } catch {
    const raw = await readFile(jsonPath, "utf8");
    const json = JSON.parse(raw) as ModelJson;
    const weightSpecs = json.weightsManifest.flatMap((group) => group.weights);
    const chunks: Buffer[] = [];
    for (const group of json.weightsManifest) {
      for (const rel of group.paths) {
        chunks.push(await readFile(path.join(dir, rel)));
      }
    }
    const joined = Buffer.concat(chunks);
    const weightData = joined.buffer.slice(joined.byteOffset, joined.byteOffset + joined.byteLength);
    return (await tf.loadLayersModel(
      tf.io.fromMemory({
        modelTopology: json.modelTopology,
        format: json.format,
        generatedBy: json.generatedBy,
        convertedBy: json.convertedBy,
        weightSpecs,
        weightData,
      }),
    )) as unknown as LayersModel;
  }
}

export async function getModels() {
  if (cached) return cached;
  const root = path.join(process.cwd(), "models", "tfjs_model");
  cached = {
    emotion: await loadFromDir(path.join(root, "emotion")),
    depression: await loadFromDir(path.join(root, "depression")),
  };
  return cached;
}

export function labelAt(kind: "emotion" | "depression", index: number): string {
  const list = labels[kind];
  return list[index] ?? `class_${index}`;
}

export { labels };
