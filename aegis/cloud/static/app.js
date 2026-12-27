// AegisAI dashboard. All content is inserted as text, never as HTML.

const main = document.getElementById("main");
const bar = document.getElementById("bar");
const notice = document.getElementById("notice");

let auth;
let config;
let workspace;
let recovering = false;

// --- Helpers ---------------------------------------------------------------

function el(tag, attributes = {}, ...children) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(attributes)) {
    if (name.startsWith("on")) node.addEventListener(name.slice(2), value);
    else if (name === "className" || name === "value" || name === "checked") node[name] = value;
    else if (value === true) node.setAttribute(name, "");
    else if (value !== false && value != null) node.setAttribute(name, value);
  }
  node.append(...children.flat().filter((child) => child != null && child !== false));
  return node;
}

function show(...nodes) {
  main.classList.remove("narrow");
  main.replaceChildren(...nodes.flat().filter(Boolean));
}

let noticeTimer;
function tell(message, tone = "good") {
  notice.replaceChildren(el("p", { className: tone }, message));
  clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => notice.replaceChildren(), 5000);
}

// Changes with every page, so that a slow answer cannot replace a newer page.
let visit = 0;

async function api(method, path, body) {
  const startedOn = visit;
  const { data } = await auth.getSession();
  if (!data.session) throw new Error("Your session ended. Sign in again.");
  const headers = { Authorization: `Bearer ${data.session.access_token}` };
  if (workspace) headers["X-Workspace-ID"] = workspace.id;
  if (body !== undefined) headers["Content-Type"] = "application/json";
  let response;
  try {
    response = await fetch(path, {
      method,
      headers,
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch {
    throw new Error("The server could not be reached. Check your connection.");
  }
  if (method === "GET" && startedOn !== visit) return new Promise(() => {});
  if (response.status === 204) return null;
  const result = await response.json().catch(() => null);
  if (!response.ok) {
    throw new Error(result?.error?.message ?? result?.detail ?? `The server answered with error ${response.status}.`);
  }
  return result;
}

// Run an action with its button disabled, and report failures.
async function busy(button, label, action) {
  const original = button.textContent;
  button.disabled = true;
  button.textContent = label;
  try {
    await action();
  } catch (error) {
    tell(error.message, "bad");
  } finally {
    button.disabled = false;
    button.textContent = original;
  }
}

function form(fields, submitLabel, busyLabel, action, ...extra) {
  const button = el("button", { type: "submit" }, submitLabel);
  return el(
    "form",
    {
      onsubmit: (event) => {
        event.preventDefault();
        const node = event.currentTarget;
        busy(button, busyLabel, () => action(new FormData(node), node));
      },
    },
    fields,
    el("div", { className: "actions" }, button, extra),
  );
}

function field(label, input, hint) {
  return el("label", {}, label, hint && el("span", { className: "hint" }, hint), input);
}

const number = (value) => Number(value).toLocaleString();
const when = (value) => (value ? new Date(value).toLocaleString([], { dateStyle: "medium", timeStyle: "short" }) : "Never");

const OUTCOMES = {
  supported: ["Supported", "good"],
  refuted: ["Refuted", "bad"],
  mixed: ["Mixed evidence", "mid"],
  insufficient: ["Not enough evidence", ""],
  review: ["Needs review", "mid"],
  reject: ["Rejected", "bad"],
  invalid: ["Invalid", "bad"],
  unusual: ["Unusual", "mid"],
};

// --- Signing in ------------------------------------------------------------

function showSignIn(mode = "in") {
  bar.hidden = true;
  const titles = { in: "Sign in to AegisAI", up: "Create your account", reset: "Reset your password" };
  const email = el("input", { type: "email", name: "email", required: true, autocomplete: "email" });
  const password = el("input", {
    type: "password",
    name: "password",
    required: true,
    minlength: 8,
    autocomplete: mode === "up" ? "new-password" : "current-password",
  });
  const submit = { in: "Sign in", up: "Create account", reset: "Send reset link" }[mode];

  show(
    el("h1", {}, titles[mode]),
    mode !== "reset" &&
      el("p", { className: "muted" }, "Check AI answers, model predictions and business data against live information."),
    form(
      [field("Email", email), mode !== "reset" && field("Password", password, mode === "up" ? "At least 8 characters" : null)],
      submit,
      "One moment",
      async () => {
        const credentials = { email: email.value, password: password.value };
        const redirect = location.origin + "/";
        if (mode === "in") {
          const { error } = await auth.signInWithPassword(credentials);
          if (error) throw error;
        } else if (mode === "up") {
          const { data, error } = await auth.signUp({ ...credentials, options: { emailRedirectTo: redirect } });
          if (error) throw error;
          if (!data.session) tell("Open the link we sent to your email to finish.");
        } else {
          const { error } = await auth.resetPasswordForEmail(email.value, { redirectTo: redirect });
          if (error) throw error;
          tell("If this account exists, a reset link is on its way.");
        }
      },
    ),
    el(
      "div",
      { className: "actions" },
      mode !== "in" && el("button", { type: "button", className: "link", onclick: () => showSignIn("in") }, "Sign in"),
      mode !== "up" && el("button", { type: "button", className: "link", onclick: () => showSignIn("up") }, "Create an account"),
      mode !== "reset" && el("button", { type: "button", className: "link", onclick: () => showSignIn("reset") }, "Forgot password"),
    ),
  );
  main.classList.add("narrow");
}

function showNewPassword() {
  bar.hidden = true;
  const password = el("input", { type: "password", required: true, minlength: 8, autocomplete: "new-password" });
  show(
    el("h1", {}, "Choose a new password"),
    form(field("New password", password, "At least 8 characters"), "Save password", "Saving", async () => {
      const { error } = await auth.updateUser({ password: password.value });
      if (error) throw error;
      recovering = false;
      tell("Password saved.");
      await start();
    }),
  );
  main.classList.add("narrow");
}

function showNewWorkspace() {
  bar.hidden = true;
  const name = el("input", { required: true, maxlength: 80, autocomplete: "organization" });
  show(
    el("h1", {}, "Name your workspace"),
    el("p", { className: "muted" }, "Your monitors, keys and history live here. Most people use their company name."),
    form(field("Workspace name", name), "Create workspace", "Creating", async () => {
      workspace = await api("POST", "/v1/workspaces", { name: name.value });
      openWorkspace();
    }),
  );
  main.classList.add("narrow");
}

// --- AI answers -------------------------------------------------------------

const ANSWER_PAGES = { answers: "Check answers", watch: "Watch your AI", claims: "Check against the web" };

function answersNav(current) {
  return el("nav", { className: "sub", "aria-label": "AI answers" }, Object.entries(ANSWER_PAGES).map(([key, label]) => el("a", { href: `#${key}`, "aria-current": key === current ? "page" : null }, label)));
}

function strictnessField() {
  return el(
    "select",
    { name: "strictness" },
    el("option", { value: "careful" }, "Careful: more answers go to a person"),
    el("option", { value: "balanced", selected: true }, "Balanced"),
    el("option", { value: "lenient" }, "Lenient: only clear problems"),
  );
}

const ANSWER_DECISIONS = {
  approve: ["No problem found", "good"],
  review: ["A person should check this", "mid"],
  reject: ["Do not show this answer", "bad"],
  unchecked: ["Not compared: no sources given", ""],
};

const SHORT_DECISIONS = { approve: "OK", review: "Check it", reject: "Hold back", unchecked: "No sources" };

function answerResult(result) {
  const [label, tone] = ANSWER_DECISIONS[result.decision];
  const doubtful = result.sentences.filter((sentence) => sentence.reasons.length);
  return el(
    "article",
    { className: `result ${tone}` },
    el("p", { className: "verdict" }, label),
    result.sentences.length > 0 && el("p", {}, result.sentences.flatMap((sentence) => [sentence.reasons.length ? el("mark", {}, sentence.text) : sentence.text, " "])),
    result.issues.length + doubtful.length > 0 &&
      el(
        "ul",
        { className: "sources" },
        result.issues.map((issue) => el("li", {}, issue)),
        doubtful.map((sentence) => el("li", {}, `“${shorten(sentence.text)}” `, sentence.reasons.join(". "))),
      ),
  );
}

const shorten = (text) => (text.length > 90 ? `${text.slice(0, 88)}…` : text);

function showAnswers() {
  const question = el("input", { maxlength: 20000 });
  const answer = el("textarea", { required: true, maxlength: 20000, rows: 4 });
  const sources = el("textarea", { rows: 6 });
  const strictness = strictnessField();
  const results = el("div", { className: "answer", "aria-live": "polite" });
  const file = el("input", { type: "file", accept: ".csv,.json", required: true });
  const fileResults = el("div", { className: "answer", "aria-live": "polite" });
  const example = el("button", { type: "button", className: "quiet", onclick: () => busy(example, "Loading", async () => {
    const row = (await loadSample("answers"))[6];
    question.value = row.question;
    answer.value = row.answer;
    sources.value = row.sources;
  }) }, "Fill in an example");
  const checkRows = async (rows) => {
    if (!rows.some((row) => row.answer != null)) throw new Error("The file needs a column called “answer”.");
    fileResults.replaceChildren();
    const checked = [];
    for (let i = 0; i < rows.length; i += 200) {
      const items = rows.slice(i, i + 200).map((row, j) => ({
        id: `row ${i + j + 1}`,
        question: String(row.question ?? ""),
        answer: String(row.answer ?? "") || "-",
        sources: row.sources == null ? [] : [row.sources].flat().map(String),
      }));
      checked.push(...(await api("POST", "/v1/answers/check", { items, strictness: strictness.value })));
    }
    fileResults.replaceChildren(...answerTable(checked, rows));
  };
  const trySample = el("button", { type: "button", className: "quiet", onclick: () => busy(trySample, "Checking", async () => checkRows(await loadSample("answers"))) }, "Try with 12 sample answers");
  show(
    answersNav("answers"),
    el("h1", {}, "Check answers"),
    el("p", { className: "muted" }, "Find statements in an AI answer that your own documents do not support."),
    form(
      [
        field("Question", question, "Optional"),
        field("What the AI answered", answer),
        field("What it should rely on", sources, "Paste the document, policy or data the AI was given."),
        field("How strict", strictness),
      ],
      "Check answer",
      "Checking",
      async () => {
        const items = [{ question: question.value, answer: answer.value, sources: sources.value.trim() ? [sources.value] : [] }];
        const [result] = await api("POST", "/v1/answers/check", { items, strictness: strictness.value });
        results.replaceChildren(answerResult(result));
      },
      example,
    ),
    results,
    el("h2", {}, "Check many answers"),
    form(field("File (CSV or JSON)", file, "With the columns question, answer and sources."), "Check file", "Checking", async () => checkRows(await readRows(file.files[0])), trySample),
    fileResults,
    el("h2", {}, "What to expect"),
    el("p", {}, "875 answers of six real AI models to questions about given texts. People had marked every mistake, and the check had never seen these answers."),
    table(["Measured with the balanced setting", "#Result"], [["Answers with a mistake", "18%"], ["Wrong answers that were flagged", "76%"], ["Answers sent to a person", "34%"], ["Mistakes among answers that passed", "7%"]]),
    el("p", { className: "muted" }, "It compares words, numbers and names. So it can doubt a correct answer in very different words, and can miss a yes that should be a no. Long summaries are harder: there it finds 43% of the wrong ones."),
  );
}

function answerTable(checked, rows) {
  const order = { reject: 0, review: 1, unchecked: 2, approve: 3 };
  const list = checked.map((result, i) => ({ result, row: rows[i] })).sort((a, b) => order[a.result.decision] - order[b.result.decision] || (b.result.risk ?? 0) - (a.result.risk ?? 0));
  const flagged = checked.filter((result) => ["reject", "review"].includes(result.decision)).length;
  const why = (result) => [...result.issues, ...result.sentences.flatMap((sentence) => sentence.reasons)].join(". ");
  const output = list.map(({ result, row }) => ({ question: row.question, answer: row.answer, decision: ANSWER_DECISIONS[result.decision][0], risk: result.risk, reasons: why(result) }));
  return [
    el("div", { className: `result ${flagged ? "mid" : "good"}` }, el("p", { className: "verdict" }, `${number(flagged)} of ${number(checked.length)} answers need a look`)),
    table(["Answer", "Result", "Why"], list.slice(0, 50).map(({ result, row }) => [shorten(String(row.answer ?? "")), SHORT_DECISIONS[result.decision], why(result)])),
    el("p", {}, el("button", { type: "button", className: "quiet", onclick: () => downloadCsv("checked-answers.csv", output) }, "Download all results")),
  ];
}

async function showWatch() {
  const monitors = (await api("GET", "/v1/monitors")).filter((monitor) => monitor.kind === "answers");
  const name = el("input", { required: true, maxlength: 80, placeholder: "Support chatbot" });
  const strictness = strictnessField();
  show(
    answersNav("watch"),
    el("h1", {}, "Watch your AI"),
    el("p", { className: "muted" }, "Your chatbot sends its answers here. AegisAI checks each one, and tells you when the AI changes or gets worse."),
    howItWorks([
      "Your system sends each question, answer and the documents the AI used.",
      "Answers come back at once as approve, review or reject. Flagged ones wait in Review.",
      "Every 15 minutes, the last day is compared with the four weeks before. You get an alert when answers get worse or look different.",
    ]),
    monitors.length > 0 && table(["AI system", "#Answers in 24 hours", "#Flagged"], monitors.map((item) => [el("a", { href: `#monitors/${item.id}` }, item.name), number(item.total_24h), number(item.flagged_24h)])),
    el("h2", {}, "Add an AI system"),
    form([field("Name", name), field("How strict", strictness)], "Start watching", "Creating", async () => {
      const created = await api("POST", "/v1/monitors", { kind: "answers", name: name.value, strictness: strictness.value });
      location.hash = `#monitors/${created.id}`;
      tell("Ready for the first answers.");
    }),
    el("h2", {}, "What to expect"),
    el("p", {}, "Tested by secretly swapping one real AI model for another, with six models and 150 new answers each time. The swap was noticed in 995 of 1,000 tries. When nothing changed, there was 1 false alarm in 200 tries."),
    el("p", { className: "muted" }, "It needs 100 answers from before the last day, and 100 from the last day."),
  );
}

// --- Check claims ----------------------------------------------------------

function claimResult(claim) {
  const [label, tone] = OUTCOMES[claim.verdict];
  return el(
    "article",
    { className: `result ${tone}` },
    el("p", { className: "verdict" }, label),
    el("p", { className: "subject" }, claim.claim),
    claimEvidence(claim),
  );
}

function claimEvidence(claim) {
  return [
    el("p", {}, claim.explanation),
    claim.sources.length > 0 &&
      el(
        "ul",
        { className: "sources" },
        claim.sources.map((source) =>
          el("li", {}, el("a", { href: source.url, target: "_blank", rel: "noopener noreferrer" }, source.title)),
        ),
      ),
    // Google requires its search suggestions to be shown. The sandbox keeps
    // that markup from running scripts or touching this page.
    (claim.search_suggestions_html ?? []).map((html) =>
      el("iframe", { srcdoc: html, sandbox: "allow-popups allow-popups-to-escape-sandbox", title: "Google Search suggestions", loading: "lazy" }),
    ),
    el("p", { className: "muted small" }, `Checked ${when(claim.checked_at)}`),
  ].flat();
}

function showVerify() {
  const text = el("textarea", { required: true, minlength: 3, maxlength: 20000, rows: 6 });
  const mode = el(
    "select",
    {},
    el("option", { value: "claim" }, "One claim"),
    el("option", { value: "answer" }, "An AI answer (up to 5 claims)"),
  );
  const results = el("div", { "aria-live": "polite" });
  const example = el("button", { type: "button", className: "quiet", onclick: () => {
    text.value = "India won the 2023 Men's Cricket World Cup final in Ahmedabad. UPI was launched in 2016 by the National Payments Corporation of India.";
    mode.value = "answer";
  } }, "Fill in an example");
  show(
    answersNav("claims"),
    el("h1", {}, "Check against the web"),
    el("p", { className: "muted" }, "Check what a chatbot or an article says against the web, with sources."),
    howItWorks([
      "Paste one claim, or a whole answer from a chatbot.",
      "AegisAI searches the web for evidence on each claim.",
      "You see what is supported, refuted or unclear, with links to the sources.",
    ]),
    config.claimsEnabled
      ? form([field("Text to check", text), field("This is", mode)], "Check", "Searching the web", async () => {
          results.replaceChildren();
          const answer = await api("POST", "/v1/claims/verify", { text: text.value, mode: mode.value });
          results.replaceChildren(
            ...answer.claims.map(claimResult),
            ...answer.failed.map((claim) =>
              el("article", { className: "result" }, el("p", { className: "verdict" }, "Could not be checked"), el("p", {}, claim)),
            ),
          );
          if (!answer.claims.length && !answer.failed.length) {
            results.append(el("p", {}, "There are no checkable claims in this text."));
          }
        }, example)
      : el("p", { className: "result" }, config.demo ? "This demo cannot search the web. Run AegisAI with your own Gemini key to check claims." : "Claim checking is not set up on this server yet."),
    el("h2", { hidden: !config.claimsEnabled }, "Result"),
    results,
  );
}

// --- Monitors --------------------------------------------------------------

async function showMonitors() {
  const monitors = await api("GET", "/v1/monitors");
  show(
    el("h1", {}, "Monitors"),
    el("p", { className: "muted" }, "Monitors check the data your systems send, and tell you when it changes."),
    monitors.length > 0 &&
      el(
        "div",
        { className: "scroll" },
        el(
          "table",
          {},
          el("thead", {}, el("tr", {}, el("th", {}, "Name"), el("th", {}, "Checks"), el("th", { className: "number" }, "Last 24 hours"), el("th", { className: "number" }, "Flagged"))),
          el(
            "tbody",
            {},
            monitors.map((item) =>
              el(
                "tr",
                {},
                el("td", {}, el("a", { href: `#monitors/${item.id}` }, item.name)),
                el("td", {}, { predictions: "Predictions", records: "Records", answers: "AI answers" }[item.kind]),
                el("td", { className: "number" }, number(item.total_24h)),
                el("td", { className: "number" }, number(item.flagged_24h)),
              ),
            ),
          ),
        ),
      ),
    el("h2", {}, monitors.length ? "Add a monitor" : "Create your first monitor"),
    monitorForm(),
  );
}

function monitorForm() {
  const kind = el("select", { name: "kind" }, el("option", { value: "predictions" }, "Model predictions"), el("option", { value: "records" }, "Business records"));
  const file = el("input", { type: "file", name: "baseline", accept: ".csv,.json" });
  const classes = field("Classes", el("input", { name: "classes", placeholder: "no, yes" }), "In the order of your model's probabilities, separated by commas");
  const rules = field(
    "Rules (JSON, optional)",
    el("textarea", { name: "rules", className: "code", placeholder: '{"amount": {"type": "number", "min": 0}, "sent_at": {"type": "datetime", "max_age_seconds": 300}}' }),
    "What each field must look like. A record that breaks a rule is invalid.",
  );
  const sync = () => {
    classes.hidden = kind.value !== "predictions";
    rules.hidden = kind.value !== "records";
    file.required = kind.value === "predictions";
  };
  kind.addEventListener("change", sync);
  sync();
  return form(
    [
      el("div", { className: "row" }, field("Name", el("input", { name: "name", required: true, maxlength: 80 })), field("Checks", kind)),
      el("br"),
      field("Normal data (CSV or JSON)", file, "At least 30 rows of typical data. AegisAI keeps only statistics, not the rows."),
      classes,
      rules,
    ],
    "Create monitor",
    "Creating",
    async (data) => {
      const body = { kind: data.get("kind"), name: data.get("name") };
      const upload = data.get("baseline");
      if (upload.size) body.baseline = await readRows(upload);
      if (body.kind === "predictions") {
        body.classes = data.get("classes").split(",").map((text) => text.trim()).filter(Boolean).map((text) => (isNaN(text) ? text : Number(text)));
      } else if (data.get("rules").trim()) {
        try {
          body.rules = JSON.parse(data.get("rules"));
        } catch {
          throw new Error("The rules are not valid JSON.");
        }
      }
      const created = await api("POST", "/v1/monitors", body);
      location.hash = `#monitors/${created.id}`;
      tell("Monitor created.");
    },
  );
}

function table(headings, rows) {
  // A heading that starts with "#" marks a column of numbers.
  const numeric = headings.map((heading) => heading.startsWith("#"));
  const cell = (tag, content, i) => el(tag, { className: numeric[i] ? "number" : "" }, content ?? "");
  return el(
    "div",
    { className: "scroll" },
    el(
      "table",
      {},
      el("thead", {}, el("tr", {}, headings.map((heading, i) => cell("th", heading.replace(/^#/, ""), i)))),
      el("tbody", {}, rows.map((row) => el("tr", {}, row.map((content, i) => cell("td", content, i))))),
    ),
  );
}

// A button that asks for a second click before it acts.
function confirmButton(label, question, busyLabel, action, className = "quiet") {
  const button = el("button", { type: "button", className }, label);
  let armed = false;
  button.addEventListener("click", () => {
    if (!armed) {
      armed = true;
      button.textContent = question;
      return;
    }
    busy(button, busyLabel, action);
  });
  return button;
}

async function readRows(file) {
  const text = (await file.text()).replace(/^\uFEFF/, "");
  if (!file.name.toLowerCase().endsWith(".json")) return parseCsv(text);
  try {
    const rows = JSON.parse(text);
    if (Array.isArray(rows)) return rows;
  } catch {
    // Reported below
  }
  throw new Error("The JSON file must hold a list of objects.");
}

function parseCsv(text) {
  const table = [[""]];
  let quoted = false;
  for (let i = 0; i < text.length; i++) {
    const row = table[table.length - 1];
    const char = text[i];
    if (quoted) {
      if (char === '"' && text[i + 1] === '"') row[row.length - 1] += text[++i];
      else if (char === '"') quoted = false;
      else row[row.length - 1] += char;
    } else if (char === '"') quoted = true;
    else if (char === ",") row.push("");
    else if (char === "\n") table.push([""]);
    else if (char !== "\r") row[row.length - 1] += char;
  }
  const [names, ...rows] = table.filter((row) => row.some((cell) => cell !== ""));
  if (!rows.length) throw new Error("The CSV file needs a header and at least one row.");
  const numeric = names.map((_, i) => rows.every((row) => !row[i]?.trim() || Number.isFinite(Number(row[i]))));
  return rows.map((row) =>
    Object.fromEntries(names.map((name, i) => [name.trim(), !row[i]?.trim() ? null : numeric[i] ? Number(row[i]) : row[i]])),
  );
}

async function showMonitor(id) {
  const monitor = await api("GET", `/v1/monitors/${encodeURIComponent(id)}`);
  const model = (await api("GET", "/v1/models")).find((candidate) => candidate.monitor_id === monitor.id);
  const total = monitor.hours.reduce((sum, hour) => sum + hour.total, 0);
  const flagged = monitor.hours.reduce((sum, hour) => sum + hour.flagged, 0);
  const item =
    monitor.kind === "answers"
      ? { id: "chat-1", question: "When is support open?", answer: "Every day.", sources: ["Support is open Monday to Friday."] }
      : monitor.kind === "predictions"
      ? { id: "order-1", features: { amount: 120 }, probabilities: [0.1, 0.9] }
      : { id: "order-1", data: { amount: 120 } };
  const remove = confirmButton("Delete monitor", "Delete it and its history?", "Deleting", async () => {
    await api("DELETE", `/v1/monitors/${encodeURIComponent(id)}`);
    location.hash = "#monitors";
    tell("Monitor deleted.");
  });

  show(
    el("p", {}, el("a", { href: model ? modelLink(model) : monitor.kind === "answers" ? "#watch" : "#monitors" }, model ? model.name : monitor.kind === "answers" ? "Watch your AI" : "All monitors")),
    el("h1", {}, monitor.name),
    el("p", { className: "muted" }, total ? `${number(total)} checked in the last 24 hours, ${number(flagged)} flagged.` : "Nothing checked in the last 24 hours."),
    total > 0 && hourBars(monitor.hours),
    monitor.quality && qualityReport(monitor.quality),
    monitor.drift && driftReport(monitor.drift, monitor.kind),
    model
      ? null
      : [
          el("h2", {}, "Send data"),
          el("p", {}, "Use an ", el("a", { href: "#keys" }, "API key"), ". ", monitor.kind === "answers" ? "Send the documents that the AI was given as sources." : "The field names must match your normal data."),
          apiExample(`/v1/monitors/${monitor.id}/${monitor.kind}`, { items: [item] }),
          remove,
        ],
  );
}

function hourBars(hours) {
  const top = Math.max(...hours.map((hour) => hour.total));
  return el(
    "div",
    { className: "bars", role: "img", "aria-label": "Items checked per hour, with flagged items in red" },
    hours.map((hour) => {
      const flagged = el("i", { className: "flagged" });
      const rest = el("i");
      flagged.style.height = `${(100 * hour.flagged) / top}%`;
      rest.style.height = `${(100 * (hour.total - hour.flagged)) / top}%`;
      return el("span", { title: `${when(hour.hour)}: ${number(hour.total)} checked, ${number(hour.flagged)} flagged` }, rest, flagged);
    }),
  );
}

function qualityReport(quality) {
  if (!quality.total || !quality.total_before) return null;
  const now = percent(quality.flagged / quality.total);
  const before = percent(quality.flagged_before / quality.total_before);
  return el(
    "section",
    {},
    el("h2", {}, "Quality"),
    el(
      "div",
      { className: `result ${quality.worse ? "bad" : "good"}` },
      el("p", { className: "verdict" }, quality.worse ? "The answers got worse" : "No clear drop in quality"),
      el("p", {}, `${now} of the answers in the last 24 hours were flagged. In the four weeks before, it was ${before}.`),
    ),
  );
}

function driftReport(drift, kind) {
  const isAi = kind === "answers";
  if (drift.waiting_for === "history") {
    return el("section", {}, el("h2", {}, "Drift"), el("p", {}, `AegisAI is learning what is normal. It needs ${drift.rows_needed} answers that are older than a day, and has ${number(drift.rows)}.`));
  }
  if (drift.status === "collecting") {
    return el("section", {}, el("h2", {}, "Drift"), el("p", {}, `Drift needs ${drift.rows_needed} rows from the last 24 hours. There are ${number(drift.rows)} so far.`));
  }
  const drifted = drift.status === "drifted";
  return el(
    "section",
    {},
    el("h2", {}, "Drift"),
    el(
      "div",
      { className: `result ${drifted ? "bad" : "good"}` },
      el("p", { className: "verdict" }, drifted ? (isAi ? "Your AI behaves differently" : "Your data has changed") : isAi ? "Your AI behaves as usual" : "Your data looks normal"),
      el("p", {}, drifted && isAi ? "Compare the AI model, its instructions, its documents and the questions with last week. One of them has changed." : drifted ? "At least one field no longer looks like your normal data. Find out why, then create a monitor with new normal data if the change is expected." : `Compared over ${number(drift.rows)} rows.`),
    ),
    el(
      "div",
      { className: "scroll" },
      el(
        "table",
        {},
        el("thead", {}, el("tr", {}, el("th", {}, isAi ? "What changed" : "Field"), el("th", {}, "State"), el("th", { className: "number" }, "Shift (above 0.25 is large)"))),
        el(
          "tbody",
          {},
          drift.fields.slice(0, 20).map((item) =>
            el("tr", {}, el("td", {}, item.name), el("td", {}, item.drifted ? "Changed" : "Normal"), el("td", { className: "number" }, item.psi.toFixed(2))),
          ),
        ),
      ),
    ),
  );
}

// --- Use cases -------------------------------------------------------------

// Each use case has a page of its own. "measured" are results on public data
// sets; benchmarks/README.md says how they were obtained.
const USE_CASES = {
  answers: {
    title: "AI answers",
    text: "Catch wrong answers, leaked private data and changes in your chatbot or AI assistant.",
  },
  files: {
    title: "Data files",
    text: "Find wrong, missing and duplicate values in a file or a live feed.",
  },
  fraud: {
    title: "Fraud",
    text: "Score every payment. Clear ones pass, doubtful ones go to a person.",
    steps: [
      "Upload past payments that you know were fraud or genuine.",
      "AegisAI learns the difference and tests itself on payments it has not seen.",
      "Score new payments. You review only the doubtful ones.",
    ],
    measured: {
      data: "284,807 real card payments by European customers, 492 of them fraud. Trained on the first 50,000 and tested on all later ones.",
      results: [
        ["Payments that needed a person", "2%"],
        ["Fraud caught by that", "84%"],
        ["Fraud that slipped through", "16%"],
        ["Genuine payments blocked by mistake", "None"],
      ],
      lesson: "Fraud changes over time. Watch the drift warning, and train again with new cases.",
    },
    train: "Train a fraud model",
    outcome: "fraud",
    riskiest: "Check these payments first",
    defaults: { name: "Payment fraud", target: "label", costly: "fraud", time: "sent_at", goal: 95 },
    guess: { target: /fraud|label|class/i, costly: /^(1|yes|y|true|fraud.*)$/i, time: /date|time|_at$/i },
  },
  lending: {
    title: "Lending",
    text: "Estimate the risk of loans and insurance claims, with a person in charge of unclear cases.",
    steps: [
      "Upload past applications and whether they were repaid.",
      "AegisAI learns what separates them and compares results between groups, such as women and men.",
      "Score new applications. Unclear ones go to a person.",
    ],
    measured: {
      data: "10,459 real home-equity credit applications (FICO). Tested on 2,092 it had not seen, with a goal of 85%.",
      results: [
        ["Decided automatically", "35%"],
        ["Of those, correct", "86%"],
        ["Goal lowered to 80%: decided automatically", "60%"],
      ],
      lesson: "Credit risk is hard to predict. Expect most cases to need a person at strict goals.",
    },
    train: "Train a risk model",
    outcome: "default",
    riskiest: "Check these applications first",
    defaults: { name: "Loan risk", target: "outcome", costly: "default", sensitive: ["gender"], goal: 85 },
    guess: { target: /default|outcome|risk|repaid|fraud|status/i, costly: /^(1|yes|y|true|bad|default.*)$/i, sensitive: /gender|(^|_)sex($|_)|race|religion|caste|marital|nationality/i },
  },
  churn: {
    title: "Churn",
    text: "See which customers are likely to leave, so you can contact them first.",
    steps: [
      "Upload past customers and whether they stayed or left.",
      "AegisAI learns the signs of leaving.",
      "Score your current customers. The list puts those most likely to leave on top.",
    ],
    measured: {
      data: "7,043 telecom customers from an IBM sample, which is fictional. Tested on 1,409 it had not seen.",
      results: [
        ["Customers who left, overall", "27%"],
        ["Left among the riskiest 10%", "73%"],
        ["Leavers found by contacting the riskiest 20%", "51%"],
        ["Leavers found by contacting the riskiest 30%", "66%"],
      ],
      lesson: "Use the ranking to choose whom to contact, not to judge a single customer.",
    },
    train: "Train a churn model",
    outcome: "leaving",
    riskiest: "Contact these customers first",
    defaults: { name: "Customer churn", target: "status", costly: "left", goal: 80 },
    guess: { target: /churn|exited|left|status/i, costly: /^(1|yes|y|true|left|churned|exited)$/i },
  },
};

async function showStart() {
  const open = await api("GET", "/v1/checks?open_only=true&limit=100");
  show(
    el("h1", {}, "What do you want to check?"),
    open.length > 0 &&
      el("p", { className: "result mid" }, `${open.length === 100 ? "100 or more" : open.length} ${open.length === 1 ? "case is" : "cases are"} waiting for a decision. `, el("a", { href: "#review" }, "Review now")),
    el(
      "ul",
      { className: "solutions" },
      Object.entries(USE_CASES).map(([key, item]) =>
        el("li", {}, el("a", { href: `#${key}` }, el("strong", {}, item.title), el("span", {}, item.text))),
      ),
    ),
    el("p", { className: "muted small after" }, "Something else to predict? ", el("a", { href: "#models" }, "Train any model"), ". Already have a model? ", el("a", { href: "#monitors" }, "Monitor it"), "."),
  );
}

function howItWorks(steps) {
  return el("ol", { className: "steps" }, steps.map((text) => el("li", {}, text)));
}

async function showUseCase(key) {
  const useCase = USE_CASES[key];
  const models = (await api("GET", "/v1/models")).filter((model) => model.options.use_case === key);
  show(
    el("h1", {}, useCase.title),
    el("p", { className: "muted" }, useCase.text),
    models.length > 0 ? modelTable(models) : howItWorks(useCase.steps),
    el("p", { className: "actions" }, el("a", { className: "button", href: `#${key}/new` }, useCase.train)),
    models.length > 0 && el("h2", {}, "How it works"),
    models.length > 0 && howItWorks(useCase.steps),
    el("h2", {}, "What to expect"),
    el("p", {}, useCase.measured.data),
    table(["Measured", "#Result"], useCase.measured.results),
    el("p", { className: "muted" }, useCase.measured.lesson),
  );
}

async function loadSample(name) {
  const response = await fetch(`/v1/samples/${name}`);
  if (!response.ok) throw new Error("The sample could not be loaded.");
  return parseCsv(await response.text());
}

// --- Files -----------------------------------------------------------------

function showFiles() {
  const results = el("div", { "aria-live": "polite" });
  const file = el("input", { type: "file", accept: ".csv,.json", required: true });
  const check = async (rows, name) => {
    results.replaceChildren();
    const report = await api("POST", "/v1/files/check", { rows });
    results.replaceChildren(...fileReport(report, rows, name));
  };
  const trySample = el("button", { type: "button", className: "quiet", onclick: () => busy(trySample, "Checking", async () => check(await loadSample("orders"), "Orders")) }, "Try with sample orders");
  show(
    el("h1", {}, USE_CASES.files.title),
    el("p", { className: "muted" }, USE_CASES.files.text),
    howItWorks([
      "Upload any table. You do not need to set up rules, and the file is not stored.",
      "AegisAI compares each value with the rest of its column and with similar rows.",
      "Fix the listed mistakes, then let AegisAI check new records the same way.",
    ]),
    form(field("Data file (CSV or JSON)", file), "Check file", "Checking", async () => check(await readRows(file.files[0]), file.files[0].name.replace(/\.\w+$/, "")), trySample),
    results,
    el("h2", {}, "What to expect"),
    el("p", {}, "95 real US government tables with typing errors and wrong numbers planted by researchers, not used while building this check."),
    table(["Measured", "#Result"], [["Flagged cells that were real mistakes", "98%"], ["Planted mistakes that were found", "47%"]]),
    el("p", { className: "muted" }, "A clean result does not prove that a file is correct. A typing error in a unique name or address, for example, looks like any other name."),
  );
}

function fileReport(report, rows, name) {
  const clean = report.problem_count === 0;
  const columns = report.columns.filter((column) => column.problems > 0).sort((a, b) => b.problems - a.problems);
  const input = el("input", { required: true, maxlength: 80, value: name.slice(0, 80) });
  return [
    el("h2", {}, "Result"),
    el(
      "div",
      { className: `result ${clean ? "good" : "bad"}` },
      el("p", { className: "verdict" }, clean ? "No mistakes found" : `${number(report.rows_with_problems)} of ${number(report.rows)} rows have a likely mistake`),
      el("p", {}, clean ? "Every value fits the rest of its column. Mistakes that look like normal values cannot be found this way." : "These are likely mistakes, not certain ones. Row 1 is the first row below the header."),
    ),
    !clean && columns.length > 0 && el("h3", {}, "By column"),
    !clean && columns.length > 0 && table(["Column", "#Problems", "#Empty cells", "#Different values"], columns.map((column) => [column.name, number(column.problems), number(column.missing), number(column.distinct)])),
    !clean && el("h3", {}, "Every problem"),
    !clean && table(["#Row", "Column", "Problem"], report.problems.map((item) => [number(item.row), item.column ?? "Whole row", item.message])),
    !clean && report.problem_count > report.problems.length && el("p", { className: "muted" }, `Showing ${number(report.problems.length)} of ${number(report.problem_count)} problems.`),
    !clean && el("p", {}, el("button", { type: "button", className: "quiet", onclick: () => downloadCsv("problems.csv", report.problems) }, "Download this list")),
    el("h2", {}, "Check new records the same way"),
    el("p", {}, "AegisAI can turn the good rows into rules and check every record your systems send."),
    form(field("Monitor name", input), "Create monitor", "Creating", async () => {
      const created = await api("POST", "/v1/files/monitor", { name: input.value, rows });
      location.hash = `#monitors/${created.id}`;
      tell("Monitor created.");
    }),
  ].filter(Boolean);
}

function downloadCsv(name, rows) {
  const names = Object.keys(rows[0]);
  const quote = (value) => {
    let text = value == null ? "" : String(value);
    // Stop spreadsheets from running a value as a formula
    if (typeof value === "string" && /^[=+\-@\t\r]/.test(text)) text = `'${text}`;
    return /[",\n\r]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text;
  };
  const text = [names, ...rows.map((row) => names.map((key) => row[key]))].map((row) => row.map(quote).join(",")).join("\n");
  const link = el("a", { href: URL.createObjectURL(new Blob(["\uFEFF" + text], { type: "text/csv" })), download: name });
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

// --- Models ----------------------------------------------------------------

// Never round up to 100%: "99.9%" and "100%" mean different things.
const percent = (share) => (share < 1 && share > 0.99 ? `${(Math.floor(1000 * share) / 10).toFixed(1)}%` : `${Math.round(100 * share)}%`);
const MODEL_STATUS = { queued: "Training", ready: "Ready", failed: "Failed" };

async function showModels() {
  const models = (await api("GET", "/v1/models")).filter((model) => !model.options.use_case);
  show(
    el("h1", {}, "Other models"),
    el("p", { className: "muted" }, "Learn from any past cases and predict the outcome of new ones."),
    models.length > 0 && modelTable(models),
    el("p", { className: "actions" }, el("a", { className: "button", href: "#models/new" }, "Train a model")),
  );
}

const modelLink = (model) => `#${model.options.use_case ?? "models"}/${model.id}`;

function modelTable(models) {
  return table(
    ["Model", "State", "Trained", "#Decided automatically"],
    models.map((model) => [
      el("a", { href: modelLink(model) }, model.name + (model.n_reviewed ? ` (with ${model.n_reviewed} ${model.n_reviewed === 1 ? "review" : "reviews"})` : "")),
      MODEL_STATUS[model.status],
      model.trained_at ? when(model.trained_at) : "",
      model.report ? percent(levelOf(model)?.automatic ?? 0) : "",
    ]),
  );
}

// The tested result of the goal in use. None when a person decides everything.
const levelOf = (model) => model.report.levels.find((level) => level.goal === model.goal);

function backLink(key) {
  return el("p", {}, el("a", { href: `#${key}` }, USE_CASES[key]?.title ?? "Other models"));
}

function showNewModel(key) {
  const useCase = USE_CASES[key];
  const settings = el("div");
  const use = (rows) => settings.replaceChildren(modelForm(rows, key));
  const file = el("input", { type: "file", accept: ".csv,.json", onchange: () => busy(trySample, "Reading", async () => file.files[0] && use(await readRows(file.files[0]))) });
  const trySample = el("button", { type: "button", className: "quiet", hidden: !useCase, onclick: () => busy(trySample, "Loading", async () => use(await loadSample(key))) }, "Try with made-up sample data");
  show(
    backLink(key),
    el("h1", {}, useCase?.train ?? "Train a model"),
    config.trainingEnabled ? null : el("p", { className: "result" }, "Model training is not set up on this server yet."),
    el("p", { className: "muted" }, "You need past cases whose outcome is known: at least 200 rows, one row per case. The data is kept so that the model can be trained again, until you delete the model."),
    field("Past cases (CSV or JSON)", file),
    el("div", { className: "actions" }, trySample),
    settings,
  );
}

function modelForm(rows, key) {
  const { defaults = {}, guess = {} } = USE_CASES[key] ?? {};
  const names = [...new Set(rows.flatMap((row) => Object.keys(row)))];
  const pick = (options, selected, empty) =>
    el("select", {}, empty && el("option", { value: "" }, empty), options.map((name) => el("option", { value: name, selected: name === selected }, name)));
  const checks = (selected) =>
    names.map((name) => el("label", { className: "check" }, el("input", { type: "checkbox", value: name, checked: selected.includes(name) }), name));
  const chosen = (boxes) => boxes.map((box) => box.firstChild).filter((box) => box.checked && box.value !== target.value).map((box) => box.value);

  const name = el("input", { required: true, maxlength: 80, value: defaults.name ?? "" });
  // Prefer the sample's name, then a telling name, then the last column.
  const likely = (known, pattern) => (names.includes(known) ? known : pattern && names.find((column) => pattern.test(column)));
  const target = pick(names, likely(defaults.target, guess.target) ?? names[names.length - 1]);
  const isTime = (column) => rows.slice(0, 50).every((row) => row[column] != null && (typeof row[column] === "number" || /^\d{4}-\d{2}-\d{2}/.test(row[column])));
  const timeColumn = likely(defaults.time, guess.time);
  const time = pick(names, timeColumn && isTime(timeColumn) ? timeColumn : null, "Not used");
  const accuracy = el("input", { type: "number", min: 51, max: 99, value: defaults.goal ?? 90, required: true });
  const costlySlot = el("div");
  const exclude = checks([]);
  const guarded = guess.sensitive ? names.filter((column) => guess.sensitive.test(column)) : [];
  const sensitive = checks(guarded.slice(0, 5));
  let costly;
  const syncCostly = () => {
    const values = [...new Set(rows.map((row) => row[target.value]).filter((value) => value != null).map(String))].sort().slice(0, 20);
    costly = pick(values, values.find((value) => guess.costly?.test(value)), "None in particular");
    costlySlot.replaceChildren(field("Outcome you cannot afford to miss", costly, "At most 10% of these may slip through as something else."));
  };
  target.addEventListener("change", syncCostly);
  syncCostly();

  return form(
    [
      el("h2", {}, `${number(rows.length)} past cases`),
      el("div", { className: "pair" }, field("Name", name), field("Column with the known outcome", target)),
      el("div", { className: "pair" }, costlySlot, field("Accuracy wanted for automatic decisions (%)", accuracy, "Cases below this go to a person.")),
      field("Date column", time, "Tests the model on your newest cases, which is closer to real use."),
      el("details", {}, el("summary", {}, "Columns the model must not use"), el("p", { className: "muted small" }, "Exclude anything that is only known after the outcome."), el("div", { className: "checks" }, exclude)),
      el("details", { open: guarded.length > 0 }, el("summary", {}, "Sensitive columns"), el("p", { className: "muted small" }, "Such as gender or age group. The model never sees them, and the report compares results between the groups."), el("div", { className: "checks" }, sensitive)),
    ],
    "Train model",
    "Sending data",
    async () => {
      const sensitiveNames = chosen(sensitive);
      const created = await api("POST", "/v1/models", {
        name: name.value,
        rows,
        options: {
          use_case: USE_CASES[key] ? key : null,
          target: target.value,
          costly_outcome: costly.value || null,
          time_column: time.value || null,
          exclude: chosen(exclude).filter((column) => column !== time.value && !sensitiveNames.includes(column)),
          sensitive: sensitiveNames.filter((column) => column !== time.value),
          min_accuracy: Number(accuracy.value) / 100,
        },
      });
      location.hash = `#${key}/${created.id}`;
    },
  );
}

async function showModel(id) {
  const model = await api("GET", `/v1/models/${encodeURIComponent(id)}`);
  const key = model.options.use_case ?? "models";
  const back = backLink(key);
  const remove = confirmButton("Delete model", "Delete it with its data and history?", "Deleting", async () => {
    await api("DELETE", `/v1/models/${model.id}`);
    location.hash = `#${key}`;
    tell("Model deleted.");
  });
  if (model.status !== "ready") {
    const failed = model.status === "failed";
    show(
      back,
      el("h1", {}, model.name),
      el(
        "div",
        { className: `result ${failed ? "bad" : ""}` },
        el("p", { className: "verdict" }, failed ? "Training failed" : "Training"),
        el("p", {}, failed ? model.problem : "This usually takes less than a minute. You can leave this page."),
      ),
      failed && workspace.role === "owner" && remove,
    );
    if (!failed) {
      const startedOn = visit;
      setTimeout(() => startedOn === visit && showModel(id).catch((error) => tell(error.message, "bad")), 2000);
    }
    return;
  }

  const { report } = model;
  const metrics = report.metrics;
  show(
    back,
    el("h1", {}, model.name),
    el("p", { className: "muted" }, `${report.algorithm}, trained on ${number(report.rows.train)} cases and tested on ${number(report.rows.test)} it had never seen.`),
    report.notes.map((note) => el("p", { className: "result mid" }, note)),
    tuner(model),
    report.riskiest_first && riskiestFirst(report.riskiest_first, USE_CASES[key]),
    el("h2", {}, "Score new cases"),
    scorer(model),
    el("h2", {}, "About this model"),
    el("details", {}, el("summary", {}, "How good is it?"), table(
      ["Measured on the test cases", "#This model", "#Always guessing the most common"],
      [
        ["Correct predictions", percent(metrics.accuracy), percent(metrics.guessing_accuracy)],
        metrics.auc != null && ["Ranks a risky case above a safe one", percent(metrics.auc), "50%"],
        ...report.per_outcome.map((item) => [`Recognises “${item.outcome}” (${number(item.rows)} cases)`, percent(item.recognised), ""]),
      ].filter(Boolean),
    )),
    el("details", {}, el("summary", {}, "What influences it most"), influences(report.influences)),
    report.groups.length > 0 && el("details", { open: true }, el("summary", {}, "Results by group"),
      el("p", { className: "muted" }, "The model did not see these columns. Large differences still need an explanation, because other columns can stand in for them."),
      table(
        ["Group", "#Cases", "#Correct", "#Automatic", ...report.per_outcome.map((item) => `#Predicted ${item.outcome}`)],
        report.groups.map((group) => [`${group.column}: ${group.group}`, number(group.rows), percent(group.accuracy), percent(group.automatic), ...report.per_outcome.map((item) => percent(group.predicted[item.outcome]))]),
      ),
    ),
    el("details", {}, el("summary", {}, "Use it from your own system"), apiExample(`/v1/models/${model.id}/score`, { items: [{ id: "case-1", data: Object.fromEntries(report.influences.slice(0, 3).map((item) => [item.column, "..."])) }] })),
    el("h2", {}, "Keep it up to date"),
    el("p", {}, `${number(model.new_reviews)} reviewed ${model.new_reviews === 1 ? "case" : "cases"} with a true outcome ready to learn from. Training again creates a second version to compare; this one keeps working.`),
    el("p", {}, el("a", { href: `#monitors/${model.monitor_id}` }, "Live volume and drift")),
    workspace.role === "owner" &&
      el(
        "div",
        { className: "actions" },
        model.new_reviews > 0 &&
          el("button", { type: "button", onclick: (event) => busy(event.currentTarget, "Starting", async () => { location.hash = `#${key}/${(await api("POST", `/v1/models/${model.id}/retrain`)).id}`; }) }, "Train again with reviews"),
        remove,
      ),
  );
}

function tuner(model) {
  const { levels } = model.report;
  const costly = model.options.costly_outcome;
  const goal = el("strong");
  const automatic = el("strong");
  const correct = el("strong");
  const missed = el("strong");
  const start = levels.findIndex((level) => level.goal === model.goal);
  // One extra position on the right: a person decides everything.
  const slider = el("input", { type: "range", min: 0, max: levels.length, value: start < 0 ? levels.length : start, "aria-label": "Accuracy wanted for automatic decisions" });
  const save = el(
    "button",
    {
      type: "button",
      hidden: true,
      onclick: () =>
        busy(save, "Saving", async () => {
          await api("PATCH", `/v1/models/${model.id}`, { goal: levels[slider.value]?.goal ?? null });
          tell("New goal saved.");
          save.hidden = true;
        }),
    },
    "Use this goal",
  );
  const update = () => {
    const level = levels[slider.value];
    goal.textContent = level ? `At least ${percent(level.goal)} correct` : "A person decides everything";
    automatic.textContent = percent(level?.automatic ?? 0);
    correct.textContent = level?.accuracy == null ? "None" : percent(level.accuracy);
    missed.textContent = percent(level?.missed ?? 0);
    slider.setAttribute("aria-valuetext", `${goal.textContent}: ${automatic.textContent} automatic`);
  };
  slider.addEventListener("input", () => {
    update();
    save.hidden = workspace.role !== "owner";
  });
  update();
  return el(
    "section",
    { className: "tuner" },
    el("p", {}, "Goal for automatic decisions: ", goal),
    slider,
    el("div", { className: "ends" }, el("span", {}, "More automatic"), el("span", {}, "More careful")),
    el("dl", {}, el("div", {}, el("dt", {}, "Decided automatically"), el("dd", {}, automatic)), el("div", {}, el("dt", {}, "Of those, correct"), el("dd", {}, correct)), costly && el("div", {}, el("dt", {}, `Of all “${costly}”, missed`), el("dd", {}, missed))),
    el("p", { className: "muted small" }, "Measured on past cases the model had never seen. All other cases go to a person."),
    save,
  );
}

function riskiestFirst(result, useCase) {
  return el(
    "section",
    {},
    el("h2", {}, "If you check the riskiest cases first"),
    el("p", {}, `Among the test cases, ${percent(result.usual)} were ${useCase ? useCase.outcome : `“${result.outcome}”`}. Checking in the model's order finds them sooner:`),
    table(
      ["You check", "#Cases", "#Share of all found", "#Real among those"],
      result.points.map((point) => [`Riskiest ${100 * point.share}%`, number(point.cases), percent(point.found), percent(point.precision)]),
    ),
  );
}

function influences(items) {
  const top = Math.max(...items.map((item) => item.importance), 1e-9);
  return el("ul", { className: "influences" }, items.map((item) => {
    const line = el("i");
    line.style.width = `${(100 * item.importance) / top}%`;
    return el("li", {}, el("span", {}, item.column), el("span", { className: "track" }, line));
  }));
}

function scorer(model) {
  const file = el("input", { type: "file", accept: ".csv,.json", required: true });
  const results = el("div", { className: "answer", "aria-live": "polite" });
  const score = async (rows) => {
    const scored = [];
    for (let i = 0; i < rows.length; i += 500) {
      scored.push(...(await api("POST", `/v1/models/${model.id}/score`, { items: rows.slice(i, i + 500).map((data, j) => ({ id: `row ${i + j + 1}`, data })) })));
    }
    const decided = scored.filter((item) => item.decision === "approve").length;
    const ranked = scored.map((item, i) => ({ item, row: rows[i] }));
    const costly = model.options.costly_outcome;
    if (costly) ranked.sort((a, b) => b.item.risk - a.item.risk);
    const output = ranked.map(({ item, row }) => ({ ...row, ...(costly && { [`chance of ${costly}`]: item.risk }), prediction: item.prediction, probability: item.confidence, decision: DECISIONS[item.decision], reasons: item.reasons.join("; ") }));
    results.replaceChildren(...[
      el("div", { className: "result good" }, el("p", { className: "verdict" }, `${number(decided)} of ${number(scored.length)} decided automatically`), el("p", {}, number(scored.length - decided), " are waiting in ", el("a", { href: "#review" }, "Review"), ".")),
      costly && el("h3", {}, USE_CASES[model.options.use_case]?.riskiest ?? "Riskiest cases"),
      costly && table(
        ["Case", `#Chance of “${costly}”`, "Next step"],
        ranked.slice(0, 10).map(({ item, row }) => [caseLabel(item.id, row, model.report.ignored_columns), percent(item.risk), item.decision === "approve" ? `Treat as “${item.prediction}”` : "A person decides"]),
      ),
      el("p", {}, el("button", { type: "button", className: "quiet", onclick: () => downloadCsv("scored.csv", output) }, costly ? "Download all, riskiest first" : "Download results")),
    ].filter(Boolean));
  };
  const trySample = el("button", { type: "button", className: "quiet", hidden: !config.demo, onclick: () => busy(trySample, "Scoring", async () => score(await loadSample(`${model.options.use_case}-new`))) }, "Try with new sample cases");
  return el(
    "div",
    {},
    form(field("New cases (CSV or JSON)", file, "Same columns as your past cases. The outcome column is not needed."), "Score file", "Scoring", async () => score(await readRows(file.files[0])), trySample),
    results,
  );
}

// Identifiers are ignored in training, which makes them easy to find again.
function caseLabel(id, row, ignored) {
  const name = ignored.find((column) => row[column] != null && /id|no|number|name/i.test(column));
  const line = id[0].toUpperCase() + id.slice(1);
  return name ? `${row[name]} (${id})` : line;
}

const DECISIONS = { approve: "act on it", review: "needs review", reject: "do not rely on it" };

function apiExample(path, body) {
  return el("pre", {}, `curl ${location.origin}${path} \\\n  -H "Authorization: Bearer $AEGIS_KEY" \\\n  -H "Content-Type: application/json" \\\n  -d '${JSON.stringify(body)}'`);
}

// --- Review ----------------------------------------------------------------

async function showReview() {
  const cases = await api("GET", "/v1/checks?open_only=true&limit=20");
  show(
    el("h1", {}, "Review"),
    el("p", { className: "muted" }, "Cases that need your decision. Models learn from your answers."),
    cases.length ? el("div", {}, cases.map(reviewCase)) : el("p", { className: "result good" }, "Nothing is waiting for you."),
    cases.length === 20 && el("button", { type: "button", className: "quiet", onclick: route }, "Load the next cases"),
  );
}

const ASSESSMENTS = { likely_problem: ["Probably a problem", "bad"], likely_fine: ["Probably fine", "good"], needs_information: ["Needs more information", "mid"] };
const TOOLS = { normal_values: "compared with normal values", similar_cases: "looked at similar cases", recent_activity: "looked at recent activity", what_if: "tested a change" };

function findingBlock(finding) {
  const [label, tone] = ASSESSMENTS[finding.assessment];
  const steps = finding.steps.map((step) => (TOOLS[step.tool] ?? step.tool) + (step.arguments.field ? ` (${step.arguments.field})` : ""));
  return el(
    "div",
    { className: `finding ${tone}` },
    el("p", { className: "verdict" }, label),
    el("p", {}, finding.summary),
    el("ul", { className: "sources" }, finding.evidence.map((text) => el("li", {}, text))),
    finding.next_steps.length > 0 && [el("p", { className: "subject" }, "Next steps"), el("ul", { className: "sources" }, finding.next_steps.map((text) => el("li", {}, text)))],
    el("p", { className: "muted small" }, `Written by AI, which can be wrong. ${steps.length ? `It ${steps.join(", ")}.` : ""}`),
  );
}

function readable(value) {
  const isTime = typeof value === "string" && /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}/.test(value) && !isNaN(Date.parse(value));
  return isTime ? when(value) : String(value);
}

function itemTable(item, isText) {
  return el("dl", { className: isText ? "item wide" : "item" }, Object.entries(item).map(([name, value]) => el("div", {}, el("dt", {}, name), el("dd", {}, value == null ? "Empty" : readable(value)))));
}

function reasonsOf(check) {
  if (check.kind === "answer") return check.details.reasons;
  return check.kind === "prediction" ? check.details.reasons : [...(check.details.errors ?? []), ...(check.details.warnings ?? [])];
}

function reviewCase(check) {
  const [label, tone] = OUTCOMES[check.outcome] ?? [check.outcome, ""];
  const agent = el("div", { "aria-live": "polite" }, check.finding && findingBlock(check.finding));
  const card = el("article", { className: `result ${tone}` });
  const decide = (text, body) => {
    const button = el("button", { type: "button", onclick: () => busy(button, "Saving", async () => {
      await api("POST", `/v1/checks/${check.id}/resolve`, body);
      card.replaceChildren(el("p", {}, `${check.subject}: answer saved.`));
    }) }, text);
    return button;
  };
  const prediction = check.kind === "prediction" && check.details.prediction;
  const investigate = el("button", { type: "button", className: "quiet", hidden: !config.claimsEnabled, onclick: () => busy(investigate, "Investigating", async () => agent.replaceChildren(findingBlock(await api("POST", `/v1/checks/${check.id}/investigate`)))) }, "Ask the AI agent");
  card.append(
    el("p", { className: "verdict" }, label),
    el("p", { className: "subject" }, `${check.monitor}: ${check.subject}`),
    ...(check.kind === "prediction" ? [el("p", {}, `The model says “${prediction}” and is ${percent(check.details.confidence)} sure.`)] : []),
    el("ul", { className: "sources" }, reasonsOf(check).map((reason) => el("li", {}, reason))),
    check.item ? itemTable(check.item, check.kind === "answer") : "",
    agent,
    el("p", { className: "question" }, { prediction: "What was the true outcome?", answer: "Is the answer wrong or harmful?" }[check.kind] ?? "Is this a real problem?"),
    el(
      "div",
      { className: "actions" },
      check.kind === "prediction"
        ? check.classes.map((outcome) => decide(String(outcome), { resolution: outcome === prediction ? "fine" : "problem", actual: String(outcome) }))
        : [decide(check.kind === "answer" ? "Yes" : "Yes, a problem", { resolution: "problem" }), decide("No, it is fine", { resolution: "fine" })],
      check.kind === "prediction" && decideLater(check, card),
      investigate,
    ),
  );
  return card;
}

function decideLater(check, card) {
  const button = el("button", { type: "button", className: "quiet", onclick: () => busy(button, "Saving", async () => {
    await api("POST", `/v1/checks/${check.id}/resolve`, { resolution: "fine" });
    card.replaceChildren(el("p", {}, `${check.subject}: closed without an outcome.`));
  }) }, "Not known, close it");
  return button;
}

// --- Activity --------------------------------------------------------------

async function showActivity() {
  const list = el("div");
  const more = el("button", { type: "button", className: "quiet", onclick: () => busy(more, "Loading", load) }, "Show older");
  let last;
  async function load() {
    const checks = await api("GET", `/v1/checks?limit=50${last ? `&before=${last}` : ""}`);
    list.append(...checks.map(checkEntry));
    if (checks.length) last = checks[checks.length - 1].id;
    more.hidden = checks.length < 50;
  }
  await load();
  show(
    settingsNav("activity"),
    el("h1", {}, "Activity"),
    el("p", { className: "muted" }, "Your checked claims, and every prediction and record that was flagged."),
    list.childElementCount ? list : el("p", {}, "Nothing here yet."),
    more,
  );
}

function checkEntry(check) {
  const [label, tone] = OUTCOMES[check.outcome] ?? [check.outcome, ""];
  const answer = check.resolution && (check.actual ? `True outcome: ${check.actual}` : check.resolution === "problem" ? "Confirmed as a problem" : "Closed as fine");
  return el(
    "article",
    { className: `result ${tone}` },
    el("p", { className: "verdict" }, label),
    el("p", { className: "subject" }, check.subject),
    check.kind === "claim"
      ? el("details", {}, el("summary", {}, "Evidence"), claimEvidence(check.details))
      : [
          el("ul", { className: "sources" }, reasonsOf(check).map((reason) => el("li", {}, reason))),
          answer && el("p", {}, answer),
          check.item && el("details", {}, el("summary", {}, "Data"), itemTable(check.item)),
          check.finding && el("details", {}, el("summary", {}, "What the AI agent found"), findingBlock(check.finding)),
          el("p", { className: "muted small" }, `${check.monitor}, ${when(check.created_at)}`),
        ],
  );
}

// --- Alerts ----------------------------------------------------------------

async function showAlerts(fresh) {
  const channels = await api("GET", "/v1/alert-channels");
  const url = el("input", { type: "url", required: true, pattern: "https://.*", placeholder: "https://hooks.slack.com/services/..." });
  const addEmail = el("button", { type: "button", hidden: !config.emailEnabled || channels.some((item) => item.kind === "email"), onclick: () => busy(addEmail, "Adding", async () => {
    await api("POST", "/v1/alert-channels", { kind: "email" });
    tell("Email alerts are on.");
    await showAlerts();
  }) }, "Email me");
  show(
    settingsNav("alerts"),
    el("h1", {}, "Alerts"),
    el("p", { className: "muted" }, "Get a message when something is flagged or your data changes. Each monitor sends at most one message about flagged items every 15 minutes."),
    fresh?.secret && el("div", { className: "result good" }, el("p", { className: "verdict" }, "Keep this signing secret"), el("p", {}, "Your system can use it to check that a message comes from AegisAI. Slack does not need it. It is not shown again."), el("pre", {}, fresh.secret)),
    channels.length > 0 &&
      table(["Sends to", "Kind", "Action"], channels.map((channel) => {
        const test = el("button", { type: "button", className: "link", onclick: () => busy(test, "Sending", async () => {
          await api("POST", `/v1/alert-channels/${channel.id}/test`);
          tell("Test alert sent.");
        }) }, "Send a test");
        return [
          el("span", { className: "break" }, channel.target),
          channel.kind === "email" ? "Email" : "Webhook",
          el("span", { className: "actions" }, test, confirmButton("Remove", "Stop these alerts?", "Removing", async () => {
            await api("DELETE", `/v1/alert-channels/${channel.id}`);
            await showAlerts();
          }, "link")),
        ];
      })),
    addEmail,
    el("h2", {}, "Add a webhook"),
    form(field("Web address", url, "Works with Slack incoming webhooks and your own systems."), "Add webhook", "Adding", async () => {
      await showAlerts(await api("POST", "/v1/alert-channels", { kind: "webhook", url: url.value }));
    }),
  );
}

// --- API keys --------------------------------------------------------------

async function showKeys(fresh) {
  const keys = await api("GET", "/v1/api-keys");
  show(
    settingsNav("keys"),
    el("h1", {}, "API keys"),
    el("p", { className: "muted" }, "Your systems use a key to send data. Keep keys on your server, never in a web page or app. ", el("a", { href: "/docs", target: "_blank" }, "API reference")),
    fresh &&
      el(
        "div",
        { className: "result good" },
        el("p", { className: "verdict" }, "Copy your new key now"),
        el("p", {}, "It is not shown again."),
        el("pre", {}, fresh.key),
        el("button", { type: "button", onclick: () => navigator.clipboard.writeText(fresh.key).then(() => tell("Key copied."), () => tell("Copying was blocked. Select the key and copy it.", "bad")) }, "Copy key"),
      ),
    keys.length > 0 &&
      el(
        "div",
        { className: "scroll" },
        el(
          "table",
          {},
          el("thead", {}, el("tr", {}, el("th", {}, "Name"), el("th", {}, "Starts with"), el("th", {}, "Last used"), el("th", {}, "Action"))),
          el(
            "tbody",
            {},
            keys.map((key) => {
              const revoke = el(
                "button",
                {
                  type: "button",
                  className: "link",
                  onclick: () => {
                    if (!revoke.dataset.armed) {
                      revoke.dataset.armed = "yes";
                      revoke.textContent = "Stop this key working?";
                      return;
                    }
                    busy(revoke, "Revoking", async () => {
                      await api("DELETE", `/v1/api-keys/${key.id}`);
                      tell("Key revoked.");
                      await showKeys();
                    });
                  },
                },
                "Revoke",
              );
              return el("tr", {}, el("td", {}, key.name), el("td", { className: "code" }, key.prefix), el("td", {}, when(key.last_used_at)), el("td", {}, revoke));
            }),
          ),
        ),
      ),
    el("h2", {}, "Create a key"),
    form(field("Name", el("input", { name: "name", required: true, maxlength: 80 }), "Where you will use it, such as “Production”"), "Create key", "Creating", async (data) => {
      await showKeys(await api("POST", "/v1/api-keys", { name: data.get("name") }));
    }),
  );
}

// --- Plan ------------------------------------------------------------------

const METRICS = { answers: "AI answers", records: "Records", predictions: "Predictions", trainings: "Model trainings", investigations: "Agent investigations", claims: "Claims" };

async function showPlan() {
  const [usage, plans] = await Promise.all([api("GET", "/v1/usage"), api("GET", "/v1/plans")]);
  const subscription = usage.subscription;
  const owner = workspace.role === "owner";
  show(
    settingsNav("plan"),
    el("h1", {}, `${usage.plan.name} plan`),
    el("p", { className: "muted" }, "Use so far this calendar month (UTC)."),
    Object.entries(METRICS).map(([metric, label]) => {
      const { used, quota } = usage.metrics[metric];
      return el("div", { className: "meter" }, el("div", {}, el("strong", {}, label), el("span", {}, `${number(used)} of ${number(quota)}`)), el("progress", { max: quota, value: used, "aria-label": label }));
    }),
    subscription && subscriptionState(subscription, owner),
    plans.length > 1 && el("h2", {}, "Plans"),
    plans.length > 1 && el("div", { className: "plans" }, plans.map((plan) => planColumn(plan, usage, owner))),
  );
}

function subscriptionState(subscription, owner) {
  const messages = {
    authenticated: "Your payment is being processed.",
    active: subscription.cancel_at_cycle_end ? `Ends on ${when(subscription.current_end)}.` : `Renews on ${when(subscription.current_end)}.`,
    pending: "The last payment failed and will be tried again. Check your payment method.",
    halted: "Payments failed repeatedly, so the plan is paused. Cancel it, then subscribe again.",
    paused: "The subscription is paused.",
  };
  const cancel = el(
    "button",
    {
      type: "button",
      className: "quiet",
      onclick: () => {
        if (!cancel.dataset.armed) {
          cancel.dataset.armed = "yes";
          cancel.textContent = "Confirm cancellation";
          return;
        }
        busy(cancel, "Cancelling", async () => {
          await api("POST", "/v1/billing/cancel");
          tell("Subscription cancelled.");
          await showPlan();
        });
      },
    },
    "Cancel subscription",
  );
  return el("section", {}, el("h2", {}, "Subscription"), el("p", {}, messages[subscription.status]), owner && !subscription.cancel_at_cycle_end && cancel);
}

function planColumn(plan, usage, owner) {
  const current = plan.id === usage.plan.id;
  const price = plan.price_minor ? new Intl.NumberFormat([], { style: "currency", currency: plan.currency }).format(plan.price_minor / 100) + " a month" : "Free";
  const choose = el(
    "button",
    {
      type: "button",
      onclick: () =>
        busy(choose, "Opening checkout", async () => {
          const { url } = await api("POST", "/v1/billing/checkout", { plan_id: plan.id });
          if (new URL(url).protocol !== "https:") throw new Error("The checkout link is not valid.");
          location.assign(url);
        }),
    },
    `Choose ${plan.name}`,
  );
  return el(
    "section",
    {},
    el("h3", {}, plan.name),
    el("p", {}, price),
    el("ul", {}, Object.entries(METRICS).map(([metric, label]) => el("li", {}, `${number(plan[`${metric}_quota`])} ${label.toLowerCase()} a month`)), el("li", {}, `${number(plan.max_models)} models and ${number(plan.max_monitors)} monitors`)),
    current ? el("p", { className: "muted" }, "Your current plan") : plan.id !== "free" && owner && !usage.subscription && choose,
  );
}

// --- Navigation ------------------------------------------------------------

const SETTINGS = { plan: "Plan", keys: "API keys", alerts: "Alerts", activity: "Activity" };
const OWNER_ONLY = ["keys", "alerts"];

function settingsNav(current) {
  return el(
    "nav",
    { className: "sub", "aria-label": "Settings" },
    Object.entries(SETTINGS)
      .filter(([key]) => workspace.role === "owner" || !OWNER_ONLY.includes(key))
      .map(([key, label]) => el("a", { href: `#${key}`, "aria-current": key === current ? "page" : null }, label)),
  );
}

// Name of each page, how to show it, and the menu entry it belongs to.
const VIEWS = {
  start: ["Start", showStart],
  answers: [USE_CASES.answers.title, showAnswers],
  watch: ["Watch your AI", showWatch, "answers"],
  claims: ["Check against the web", showVerify, "answers"],
  files: [USE_CASES.files.title, showFiles],
  ...Object.fromEntries(["fraud", "lending", "churn"].map((key) => [key, [USE_CASES[key].title, (id) => (id === "new" ? showNewModel(key) : id ? showModel(id) : showUseCase(key))]])),
  models: ["Other models", (id) => (id === "new" ? showNewModel("models") : id ? showModel(id) : showModels()), "start"],
  review: ["Review", showReview],
  monitors: ["Monitors", (id) => (id ? showMonitor(id) : showMonitors())],
  plan: ["Settings", showPlan],
  keys: ["API keys", () => showKeys(), "plan"],
  alerts: ["Alerts", () => showAlerts(), "plan"],
  activity: ["Activity", showActivity, "plan"],
};

async function route() {
  if (!workspace) return;
  visit++;
  const [name, id] = location.hash.slice(1).split("/");
  const allowed = Object.hasOwn(VIEWS, name) && (workspace.role === "owner" || !OWNER_ONLY.includes(name));
  const view = allowed ? name : "start";
  document.getElementById("nav").replaceChildren(
    ...Object.entries(VIEWS)
      .filter(([key, [, , parent]]) => !parent && !(config.demo && key === "plan"))
      .map(([key, [label]]) => el("a", { href: `#${key}`, "aria-current": key === (VIEWS[view][2] ?? view) ? "page" : null }, label)),
  );
  document.title = `${VIEWS[view][0]} | AegisAI`;
  try {
    await VIEWS[view][1](id);
  } catch (error) {
    show(el("h1", {}, "This page did not load"), el("p", {}, error.message), el("button", { type: "button", onclick: route }, "Try again"));
  }
  main.focus({ preventScroll: true });
  scrollTo(0, 0);
}

function openWorkspace() {
  bar.hidden = false;
  route();
}

async function start() {
  workspace = undefined;
  const { data } = await auth.getSession();
  if (!data.session) return showSignIn();
  if (recovering) return showNewPassword();
  try {
    [workspace] = await api("GET", "/v1/workspaces");
    if (workspace) openWorkspace();
    else showNewWorkspace();
  } catch (error) {
    show(el("h1", {}, "AegisAI did not load"), el("p", {}, error.message), el("button", { type: "button", onclick: start }, "Try again"));
  }
}

addEventListener("hashchange", route);
document.getElementById("sign-out").addEventListener("click", () => auth.signOut());

config = await fetch("/config.json").then((response) => response.json());
auth = supabase.createClient(config.supabaseUrl, config.supabaseKey).auth;
let currentUser;
auth.onAuthStateChange((event, session) => {
  if (event === "PASSWORD_RECOVERY") recovering = true;
  const user = session?.user?.id ?? null;
  // Token refreshes also arrive here and must not reset the page.
  if (user !== currentUser || event === "PASSWORD_RECOVERY") {
    currentUser = user;
    // supabase-js holds a lock during this callback; call it back afterwards.
    setTimeout(start, 0);
  }
});
