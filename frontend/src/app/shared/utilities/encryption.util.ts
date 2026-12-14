// src/app/utils/encryption.util.ts
import { environment } from '../../../environments/environment';

export class EncryptionUtil {
  private static readonly enc = new TextEncoder();
  private static readonly dec = new TextDecoder();

  static async encrypt(data:unknown):Promise<string> {
    if (!environment.encryptionEnabled) {
      return typeof data === 'string' ? data : JSON.stringify(data);
    }

    const header = { alg: 'dir', enc: 'A256GCM' };
    const headerStr = JSON.stringify(header);
    const aad = this.enc.encode(headerStr);
    const iv = crypto.getRandomValues(new Uint8Array(16));
    const key = await this.importKey();

    const plaintext = this.enc.encode(typeof data === 'string' ? data : JSON.stringify(data));

    const cipherBuf = await crypto.subtle.encrypt(
      { name: 'AES-GCM', iv: new Uint8Array(iv), additionalData: new Uint8Array(aad), tagLength: 128 },
      key,
      new Uint8Array(plaintext)
    );

    const cipherBytes = new Uint8Array(cipherBuf);
    const tag = cipherBytes.slice(cipherBytes.length - 16);
    const ciphertext = cipherBytes.slice(0, cipherBytes.length - 16);

    const parts = [
      this.b64urlEncode(this.enc.encode(headerStr)),
      '', // encryptedKey (dir mode)
      this.b64urlEncode(iv),
      this.b64urlEncode(ciphertext),
      this.b64urlEncode(tag)
    ];

    return parts.join('.');
  }

  static async decrypt(jwe:string):Promise<unknown> {
    if (!environment.encryptionEnabled) {return jwe;}

    const parts = jwe.split('.');
    if (parts.length !== 5) {return jwe;}

    const [headerB64u, encKey, ivB64u, ctB64u, tagB64u] = parts;
    if (encKey) {throw new Error('Key wrapping not supported (dir mode only).');}

    const headerStr = new TextDecoder().decode(this.b64urlDecode(headerB64u));
    const aad = this.enc.encode(headerStr);
    const iv = this.b64urlDecode(ivB64u);
    const ciphertext = this.b64urlDecode(ctB64u);
    const tag = this.b64urlDecode(tagB64u);

    const cipherWithTag = new Uint8Array(ciphertext.length + tag.length);
    cipherWithTag.set(ciphertext);
    cipherWithTag.set(tag, ciphertext.length);

    const key = await this.importKey();

    const plainBuf = await crypto.subtle.decrypt(
      { name: 'AES-GCM', iv: new Uint8Array(iv), additionalData: new Uint8Array(aad), tagLength: 128 },
      key,
      new Uint8Array(cipherWithTag)
    );

    const text = this.dec.decode(plainBuf);
    try { return JSON.parse(text); }
 catch { return text; }
  }

  // Optional sessionStorage helpers
  static async setItem(key:string, value:unknown) {
    const encrypted = await this.encrypt(value);
    sessionStorage.setItem(key, encrypted);
  }

  static async getItem(key:string):Promise<unknown> {
    const item = sessionStorage.getItem(key);
    if (!item) {return undefined;}
    return this.decrypt(item);
  }

  private static assertKey() {
    if (!environment.encryptionEnabled) {return;}
    const k = environment.encryptionKey || '';
    if (k.length !== 32) {
      throw new Error('encryptionKey must be exactly 32 characters (AES-256).');
    }
  }

  // ---- base64url helpers ----
  private static b64urlEncode(buf:ArrayBuffer | Uint8Array):string {
    const bytes = buf instanceof Uint8Array ? buf : new Uint8Array(buf);
    let bin = '';
    for (const byte of bytes) {bin += String.fromCodePoint(byte);}
    return btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/g, '');
  }

  private static b64urlDecode(s:string):Uint8Array {
    s = s.replace(/-/g, '+').replace(/_/g, '/');
    const pad = s.length % 4 ? 4 - (s.length % 4) : 0;
    s += '='.repeat(pad);
    const bin = atob(s);
    const out = new Uint8Array(bin.length);
    for (const [i, char] of [...bin].entries()) {out[i] = char.codePointAt(0)!;}
    return out;
  }

  private static async importKey():Promise<CryptoKey> {
    this.assertKey();
    return crypto.subtle.importKey(
      'raw',
      this.enc.encode(environment.encryptionKey),
      { name: 'AES-GCM' },
      false,
      ['encrypt', 'decrypt']
    );
  }
}
