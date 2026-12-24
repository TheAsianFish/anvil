/** Same-origin downloads with one shared progress total, checked against the manifest. */

interface Manifest {
  files: Record<string, { sha256: string; bytes: number }>;
}

export class Downloads {
  private received = 0;
  private total = 0;

  constructor(private readonly onProgress: (received: number, total: number) => void) {}

  async bytes(url: string, size: number, sha256?: string): Promise<Uint8Array<ArrayBuffer>> {
    this.total += size;
    const response = await fetch(url);
    if (!response.ok || !response.body) throw new Error(`${url}: HTTP ${response.status}`);
    const chunks: Uint8Array[] = [];
    let length = 0;
    const reader = response.body.getReader();
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      length += value.length;
      this.received += value.length;
      this.onProgress(this.received, this.total);
    }
    const out = new Uint8Array(length);
    let at = 0;
    for (const chunk of chunks) {
      out.set(chunk, at);
      at += chunk.length;
    }
    // `crypto.subtle` exists only on https and localhost; Pages is https.
    if (sha256 && globalThis.crypto?.subtle) {
      const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", out));
      const hex = Array.from(digest, (b) => b.toString(16).padStart(2, "0")).join("");
      if (hex !== sha256) {
        throw new Error(`${url} does not match the manifest's SHA-256; reload the page`);
      }
    }
    return out;
  }
}

/** The files under `public/model/`, each fetched by its manifest entry. */
export class Bundle {
  private constructor(
    private readonly base: string,
    private readonly manifest: Manifest,
    readonly downloads: Downloads,
  ) {}

  static async open(base: string, downloads: Downloads): Promise<Bundle> {
    const response = await fetch(`${base}manifest.json`, { cache: "no-cache" });
    if (!response.ok) throw new Error(`manifest.json: HTTP ${response.status}`);
    return new Bundle(base, (await response.json()) as Manifest, downloads);
  }

  get(name: string): Promise<Uint8Array<ArrayBuffer>> {
    const entry = this.manifest.files[name];
    if (!entry) throw new Error(`the manifest has no ${name}`);
    // The hash in the URL keeps a cached file from an older deploy out.
    const url = `${this.base}${name}?v=${entry.sha256.slice(0, 12)}`;
    return this.downloads.bytes(url, entry.bytes, entry.sha256);
  }
}
