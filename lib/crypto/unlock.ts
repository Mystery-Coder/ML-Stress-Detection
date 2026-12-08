import { b64ToBytes, deriveKey } from "./pbkdf2";
import type { ResultSeal } from "./seal";

export async function unlockResults<T>(passcode: string, seal: ResultSeal): Promise<T> {
  try {
    const salt = b64ToBytes(seal.salt);
    const iv = b64ToBytes(seal.iv);
    const ciphertext = b64ToBytes(seal.ciphertext);
    const key = await deriveKey(passcode, salt);
    const ivCopy = new Uint8Array(iv);
    const ctCopy = new Uint8Array(ciphertext);
    const plain = await crypto.subtle.decrypt({ name: "AES-GCM", iv: ivCopy }, key, ctCopy);
    return JSON.parse(new TextDecoder().decode(plain)) as T;
  } catch {
    throw new Error("Invalid key");
  }
}
