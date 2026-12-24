// Cloudflare Worker: proxies rewrite requests to a Runpod serverless vLLM endpoint.
// Secrets/vars: RUNPOD_API_KEY (secret), RUNPOD_ENDPOINT_ID (var), ALLOWED_ORIGIN (var).
const MODELS = new Set(["linkedin-reversed", "linkedin-added"]);
const SYSTEM = "Rewrite the LinkedIn post the user gives you. Keep its facts and its point. Return only the rewritten post.";

function cors(env) {
  return {
    "Access-Control-Allow-Origin": env.ALLOWED_ORIGIN || "https://maxi8765.github.io",
    "Access-Control-Allow-Methods": "POST, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type",
  };
}
const json = (obj, status, env) =>
  new Response(JSON.stringify(obj), { status, headers: { "Content-Type": "application/json", ...cors(env) } });

export default {
  async fetch(req, env) {
    if (req.method === "OPTIONS") return new Response(null, { headers: cors(env) });
    const url = new URL(req.url);
    if (req.method !== "POST" || url.pathname !== "/rewrite") return json({ error: "Not found" }, 404, env);
    let body;
    try { body = await req.json(); } catch { return json({ error: "Bad JSON" }, 400, env); }
    const text = String(body.text || "").trim();
    if (!MODELS.has(body.mode)) return json({ error: "Unknown model" }, 400, env);
    if (!text || text.length > 3000) return json({ error: "Post must be 1 to 3,000 characters" }, 400, env);

    const r = await fetch(`https://api.runpod.ai/v2/${env.RUNPOD_ENDPOINT_ID}/openai/v1/chat/completions`, {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: `Bearer ${env.RUNPOD_API_KEY}` },
      body: JSON.stringify({
        model: body.mode,
        messages: [{ role: "system", content: SYSTEM }, { role: "user", content: text }],
        temperature: 0,
        max_tokens: 700,
      }),
    });
    if (!r.ok) return json({ error: `Model service returned ${r.status}` }, 502, env);
    const j = await r.json();
    const out = j?.choices?.[0]?.message?.content;
    if (!out) return json({ error: "Empty response from model" }, 502, env);
    return json({ text: out }, 200, env);
  },
};
