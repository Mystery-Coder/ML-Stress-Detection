export const EMOTION_Y_ORDER = [
  "calm",
  "fearful",
  "disgust",
  "sad",
  "angry",
  "happy",
  "surprised",
  "neutral",
] as const;

export const DEPRESSION_Y_ORDER = ["low", "med", "high"] as const;

export type EmotionLabel = (typeof EMOTION_Y_ORDER)[number];
export type DepressionLabel = (typeof DEPRESSION_Y_ORDER)[number];

export function countEmotions(emotions: readonly string[]): Record<string, number> {
  const counts: Record<string, number> = {};
  for (const emotion of emotions) {
    counts[emotion] = (counts[emotion] ?? 0) + 1;
  }
  return counts;
}

export function orderedEmotionCounts(counts: Record<string, number>) {
  const known = new Set<string>(EMOTION_Y_ORDER);
  const rows: { emotion: string; count: number }[] = EMOTION_Y_ORDER.filter(
    (emotion) => (counts[emotion] ?? 0) > 0,
  ).map((emotion) => ({ emotion, count: counts[emotion] ?? 0 }));
  for (const [emotion, count] of Object.entries(counts)) {
    if (!known.has(emotion) && count > 0) rows.push({ emotion, count });
  }
  return rows;
}
