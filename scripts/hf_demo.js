// Stands in for the server in the Hugging Face demo. It answers with results
// that scripts/build_hf_demo.py recorded from the real application.

const demo = JSON.parse(document.getElementById("demo-data").textContent);
const ONLY_SAMPLES = "This demo only works with the sample data. Run AegisAI yourself to use your own files.";

function demoAnswer(method, url, body) {
  const [path, query] = url.split("?");
  const parameters = new URLSearchParams(query);
  const [, , kind, id, action] = path.split("/");
  const fail = (message) => [400, { error: { message } }];

  if (path === "/config.json") return [200, { supabaseUrl: "", supabaseKey: "", claimsEnabled: false, trainingEnabled: true, emailEnabled: false, demo: true }];
  if (kind === "samples") return [200, demo.samples[id]];
  if (kind === "workspaces") return [200, [{ id: "demo", name: "Demo", role: "member" }]];
  if (kind === "checks" && method === "GET") {
    const before = Number(parameters.get("before") ?? Infinity);
    const open = parameters.get("open_only") === "true";
    return [200, demo.checks.filter((check) => check.id < before && !(open && check.resolution)).slice(0, Number(parameters.get("limit") ?? 50))];
  }
  if (kind === "checks" && action === "resolve") {
    Object.assign(demo.checks.find((check) => check.id === Number(id)), body);
    return [204, null];
  }
  if (kind === "models" && method === "GET") return id ? [200, demo.models.find((model) => model.id === id)] : [200, demo.models];
  if (kind === "models" && action === "score") {
    const recorded = demo.scores[id];
    const same = body.items.length === recorded.items && JSON.stringify(body.items[0].data) === JSON.stringify(JSON.parse(recorded.first)); // 2.0 becomes 2
    return same ? [200, recorded.results] : fail(ONLY_SAMPLES);
  }
  if (kind === "models" && method === "POST") {
    const model = demo.models.find((item) => item.options.use_case === body.options.use_case);
    return model && body.rows.length === demo.sizes[model.id] ? [202, { id: model.id }] : fail(ONLY_SAMPLES);
  }
  if (kind === "monitors" && method === "GET") return id ? [200, demo.monitors.find((monitor) => monitor.id === id)] : [200, demo.monitors.filter((monitor) => monitor.kind !== "predictions")];
  if (path === "/v1/answers/check") {
    const recorded = body.items.map((item) => demo.answers[body.strictness][item.answer + (item.sources[0] ?? "")]);
    return recorded.every(Boolean) ? [200, recorded] : fail("This demo only knows the sample answers. Run AegisAI yourself to check your own.");
  }
  if (path === "/v1/files/check") return body.rows.length === demo.orders.rows ? [200, demo.orders] : fail(ONLY_SAMPLES);
  return fail(ONLY_SAMPLES);
}

window.fetch = async (url, options = {}) => {
  const [status, answer] = demoAnswer(options.method ?? "GET", String(url), options.body && JSON.parse(options.body));
  if (status === 204) return new Response(null, { status });
  return new Response(typeof answer === "string" ? answer : JSON.stringify(answer), { status });
};

const session = { access_token: "demo", user: { id: "demo" } };
window.supabase = {
  createClient: () => ({
    auth: {
      getSession: async () => ({ data: { session } }),
      onAuthStateChange: (callback) => callback("SIGNED_IN", session),
    },
  }),
};
document.getElementById("sign-out").hidden = true;
