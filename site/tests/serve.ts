/** Serves `dist/` under /anvil/, as GitHub Pages does: static files, no special headers. */
import { createReadStream, existsSync, statSync } from "node:fs";
import { createServer } from "node:http";
import { extname, join, normalize } from "node:path";

const DIST = join(import.meta.dirname, "..", "dist");
const PREFIX = "/anvil/";
const TYPES: Record<string, string> = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript",
  ".css": "text/css",
  ".json": "application/json",
  ".wasm": "application/wasm",
};

createServer((request, response) => {
  const path = decodeURIComponent(new URL(request.url ?? "/", "http://localhost").pathname);
  const relative = normalize(path.slice(PREFIX.length) || "index.html");
  const file = join(DIST, relative);
  const found =
    path.startsWith(PREFIX) &&
    !relative.startsWith("..") &&
    existsSync(file) &&
    statSync(file).isFile();
  if (!found) {
    response.writeHead(404).end();
    return;
  }
  response.writeHead(200, {
    "content-type": TYPES[extname(file)] ?? "application/octet-stream",
    "content-length": statSync(file).size,
  });
  createReadStream(file).pipe(response);
}).listen(4173, "127.0.0.1");
