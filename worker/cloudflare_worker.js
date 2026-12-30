/**
 * Cloudflare Worker: GitHub Release Video Stream Proxy
 *
 * Why this exists:
 *   GitHub Releases serves .mp4 files with `Content-Type: application/octet-stream`,
 *   which causes Safari / iOS mobile browsers to download instead of playing inline
 *   in HTML5 <video> tags. This lightweight Worker proxies `GET /<tag>/<filename>.mp4`
 *   from GitHub Releases, rewrites the Content-Type to `video/mp4`, forwards HTTP
 *   Range requests (instant scrubbing/seeking!), and caches at Cloudflare's edge.
 *
 * Setup:
 *   1. Create a free Cloudflare Worker at https://dash.cloudflare.com
 *   2. Paste this script and set `GITHUB_OWNER` and `GITHUB_REPO` (or Worker env vars).
 *   3. Deploy and pass `--worker-url https://<your-worker>.workers.dev` to publish_release.py.
 */

const DEFAULT_OWNER = "nghyjohn";
const DEFAULT_REPO = "football-highlights";

export default {
  async fetch(request, env) {
    if (request.method === "OPTIONS") {
      return new Response(null, {
        status: 204,
        headers: {
          "Access-Control-Allow-Origin": "*",
          "Access-Control-Allow-Methods": "GET, HEAD, OPTIONS",
          "Access-Control-Allow-Headers": "Range",
        },
      });
    }

    if (request.method !== "GET" && request.method !== "HEAD") {
      return new Response("Method Not Allowed", { status: 405 });
    }

    const url = new URL(request.url);
    const parts = url.pathname.replace(/^\/+/, "").split("/");
    if (parts.length !== 2 || !parts[0] || !parts[1].endsWith(".mp4")) {
      return new Response("Usage: /<release-tag>/<filename>.mp4", { status: 400 });
    }

    const [tag, file] = parts;
    // Strict allowlist on tag & filename to prevent SSRF / path traversal
    if (!/^[A-Za-z0-9._-]+$/.test(tag) || !/^[A-Za-z0-9._-]+\.mp4$/.test(file)) {
      return new Response("Invalid path", { status: 400 });
    }

    const owner = (env && env.GITHUB_OWNER) || DEFAULT_OWNER;
    const repo = (env && env.GITHUB_REPO) || DEFAULT_REPO;
    const upstream = `https://github.com/${owner}/${repo}/releases/download/${encodeURIComponent(tag)}/${encodeURIComponent(file)}`;

    const upstreamHeaders = new Headers();
    const range = request.headers.get("Range");
    if (range) upstreamHeaders.set("Range", range);
    upstreamHeaders.set("User-Agent", "football-highlights-video-proxy");

    const resp = await fetch(upstream, {
      method: request.method,
      headers: upstreamHeaders,
      redirect: "follow",
    });

    if (!resp.ok && resp.status !== 206) {
      return new Response(`Upstream error (${resp.status})`, { status: resp.status });
    }

    const headers = new Headers(resp.headers);
    headers.set("Content-Type", "video/mp4");
    headers.set("Accept-Ranges", "bytes");
    headers.set("Access-Control-Allow-Origin", "*");
    headers.set("Cache-Control", "public, max-age=86400");
    headers.delete("Content-Disposition");

    return new Response(resp.body, {
      status: resp.status,
      statusText: resp.statusText,
      headers,
    });
  },
};
