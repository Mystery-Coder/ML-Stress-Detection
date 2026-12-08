import { bytesToB64, deriveKey } from "./pbkdf2";

export type ResultSeal = {
  ciphertext: string;
  iv: string;
  salt: string;
};

export async function sealResults(passcode: string, payload: unknown): Promise<ResultSeal> {
  const salt = crypto.getRandomValues(new Uint8Array(16));
  const iv = crypto.getRandomValues(new Uint8Array(12));
  const key = await deriveKey(passcode, salt);
  const encoded = new TextEncoder().encode(JSON.stringify(payload));
  const ciphertext = await crypto.subtle.encrypt({ name: "AES-GCM", iv }, key, encoded);
  return {
    ciphertext: bytesToB64(ciphertext),
    iv: bytesToB64(iv),
    salt: bytesToB64(salt),
  };
}
