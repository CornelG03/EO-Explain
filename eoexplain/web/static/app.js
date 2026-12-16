/* EO-Explain front end. Plain JavaScript, no dependencies.
   All server data is inserted with textContent, never as HTML. */
"use strict";

const $ = (selector) => document.querySelector(selector);

function el(tag, attrs, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children.flat(Infinity)) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

async function api(path, options) {
  const response = await fetch(path, options);
  let body = null;
  try { body = await response.json(); } catch (error) { /* non-JSON error page */ }
  if (!response.ok) throw new Error((body && body.error) || `Request failed (${response.status})`);
  return body;
}

const post = (path, payload) =>
  api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });

const state = { patient: null, types: {}, status: null, loaded: {} };
const STRATEGY_NAMES = {
  "hybrid": "cue rules, then similarity (default)",
  "rules": "cue rules only",
  "kb-sim": "similarity to ontology text and question bank",
  "eo-sim": "similarity to ontology text only",
  "llm": "language model",
};
const fmt = (n) => Number(n).toFixed(1);

/* ------------------------------------------------------------------ tabs */
function showView(name) {
  document.querySelectorAll(".tabs button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.view === name)));
  document.querySelectorAll(".view").forEach((v) => { v.hidden = v.id !== `view-${name}`; });
  if (name === "ontology" && !state.loaded.ontology) loadTypes();
  if (name === "cq" && !state.loaded.cq) loadCompetencyQuestions();
  if (name === "coverage") loadCoverage();
  if (name === "experiments" && !state.loaded.experiments) loadExperiments();
}
document.querySelectorAll(".tabs button").forEach((b) => b.addEventListener("click", () => showView(b.dataset.view)));

/* --------------------------------------------------------------- patient */
async function loadPatient(pid) {
  const p = await api(`/api/patients/${encodeURIComponent(pid)}`);
  state.patient = p;
  $("#vignette").textContent = p.vignette;
  const table = $("#features");
  table.replaceChildren();
  const groups = [["Clinical findings", (f) => !f.context && !f.derived], ["Derived by the system", (f) => f.derived],
                  ["Circumstances", (f) => f.context]];
  for (const [title, test] of groups) {
    table.append(el("tr", { class: "group" }, el("td", { colspan: "2", text: title })));
    for (const f of p.features.filter(test)) {
      const flagged = f.raw === true;
      table.append(el("tr", { class: flagged ? "flag" : "" }, el("td", { text: f.label }), el("td", { text: f.value })));
    }
  }
  const box = $("#recommendation");
  box.replaceChildren();
  const max = Math.max(1, ...p.options.map((o) => o.score));
  for (const o of p.options) {
    const top = o.code === p.recommended_code;
    const row = el("div", { class: `option${top ? " top" : ""}${o.excluded ? " excluded" : ""}` },
      el("span", { class: "name", text: o.label + (top ? " (recommended)" : "") }),
      el("span", { class: "score", text: o.excluded ? "excluded" : fmt(o.score) }));
    if (!o.excluded) {
      row.append(el("div", { class: "bar" }, el("span", { style: `width:${Math.max(0, o.score) / max * 100}%` })));
    } else {
      row.append(el("div", { class: "why", text: o.excluded_by.join("; ") }));
    }
    box.append(row);
  }
  const chips = $("#suggestions");
  chips.replaceChildren();
  for (const s of p.suggested) {
    chips.append(el("button", { type: "button", title: `expects: ${s.type.replace("_", " ")}`,
      onclick: () => { $("#question").value = s.question; ask(); } }, s.question));
  }
}

/* ------------------------------------------------------------------- ask */
async function ask() {
  const question = $("#question").value.trim();
  const error = $("#ask-error");
  error.hidden = true;
  if (!question) { error.textContent = "Type a question first."; error.hidden = false; return; }
  const button = $("#ask-form button[type=submit]");
  button.disabled = true;
  button.textContent = "Asking";
  try {
    const result = await post("/api/ask", {
      patient: state.patient.id, question, strategy: $("#strategy").value,
      verbaliser: $("#use-llm").checked ? "llm" : "template",
    });
    const thread = $("#thread");
    const empty = thread.querySelector(".empty");
    if (empty) empty.remove();
    thread.prepend(renderExchange(result));
    $("#question").value = "";
  } catch (problem) {
    error.textContent = problem.message;
    error.hidden = false;
  } finally {
    button.disabled = false;
    button.textContent = "Ask";
  }
}
$("#ask-form").addEventListener("submit", (event) => { event.preventDefault(); ask(); });

function renderSections(sections) {
  const out = [];
  for (const s of sections) {
    if (s.kind === "p") out.push(el("p", { text: s.text }));
    else if (s.kind === "caveat") out.push(el("p", { class: "caveat", text: s.text }));
    else {
      out.push(el("h4", { text: s.title }));
      out.push(el(s.kind, {}, s.items.map((item) => el("li", { text: item }))));
    }
  }
  return out;
}

function renderExchange(r) {
  const c = r.classification;
  const mapping = el("div", { class: "mapping" }, "Understood as a request for");
  if (r.type) {
    mapping.append(el("span", { class: "chip", text: r.type_label }));
    if (c.evidence) mapping.append(el("span", { text: `(${c.evidence})` }));
  } else {
    mapping.append(el("span", { class: "chip warn", text: "no explanation type recognised" }));
  }
  if (r.parameters.length) mapping.append(el("span", { text: "Parameters: " + r.parameters.join("; ") }));

  const answer = el("div", { class: `answer${r.supported ? "" : " unsupported"}` },
    el("p", { class: "headline", text: r.headline }));
  if (r.llm_text) {
    answer.append(el("p", { text: r.llm_text }), el("p", { class: "llm-note",
      text: "Reworded by the language model from the facts below; the rewording passed the grounding check." }));
  } else {
    answer.append(...renderSections(r.sections));
    if (r.verbalised_by !== "template") answer.append(el("p", { class: "llm-note", text: `Text: ${r.verbalised_by}` }));
  }

  const inspector = el("div", { class: "inspector" });
  inspector.append(mappingPanel(r));
  if (r.supported) {
    inspector.append(componentsPanel(r), reasonerPanel(r));
  }
  inspector.append(el("details", {}, el("summary", {}, "RDF ", el("span", { text: "the triples stored for this exchange (Turtle)" })),
    el("div", { class: "body" }, el("pre", { class: "code", text: r.turtle }))));

  return el("article", { class: "exchange" },
    el("header", {}, el("p", { class: "asked" }, r.question, " ", el("span", { text: `about patient ${r.patient}` })), mapping),
    answer, inspector);
}

function mappingPanel(r) {
  const rows = Object.entries(r.strategies).map(([name, p]) => el("tr", {},
    el("td", { text: STRATEGY_NAMES[name] || name }),
    el("td", { text: p.type ? state.types[p.type] || p.type : "no answer" }),
    el("td", { text: p.evidence || "" })));
  return el("details", {},
    el("summary", {}, "Question mapping ", el("span", { text: "how each strategy classified the question" })),
    el("div", { class: "body" },
      el("table", { class: "strategies" },
        el("tr", {}, el("th", { text: "Strategy" }), el("th", { text: "Explanation type" }), el("th", { text: "Why" })), rows),
      el("p", { class: "timing", text: `Classified in ${r.timing_ms.classify} ms, built in ${r.timing_ms.build} ms, ` +
        `stored and checked in ${r.timing_ms.store_and_reason} ms (total ${r.timing_ms.total} ms).` })));
}

function componentsPanel(r) {
  return el("details", { open: true },
    el("summary", {}, "Built from ", el("span", { text: `${r.components.length} components, each an instance of an ontology class` })),
    el("div", { class: "body" }, el("table", { class: "components" },
      el("tr", {}, el("th", { text: "Role" }), el("th", { text: "Ontology class" }), el("th", { text: "Content" })),
      r.components.map((c) => el("tr", {}, el("td", { text: c.role }),
        el("td", {}, el("span", { class: "chip", text: c.eo_class })), el("td", { text: c.label }))))));
}

function reasonerPanel(r) {
  const z = r.reasoner;
  const body = el("div", { class: "body" });
  body.append(el("p", {},
    "The explanation is stored as a plain Explanation; its type is inferred from what it is based on. Intended: ",
    el("span", { class: "chip", text: z.intended }), " Inferred: ",
    z.inferred.map((label) => [el("span", { class: "chip", text: label }), " "]),
    el("span", { class: `chip ${z.conforms ? "ok" : "warn"}`, text: z.conforms ? "conforms" : "does not conform" })));
  for (const j of z.justification) {
    body.append(el("p", { class: "muted", text: `Sufficiency condition of ${j.class} that is satisfied:` }),
      el("div", { class: "axiom", text: j.condition }),
      el("ul", { class: "edges" }, j.edges.map((e) => el("li", {},
        e.subject, " ", el("span", { class: "prop", text: `${e.property} ` }), e.object, " ",
        el("span", { class: "cls", text: e.object_is ? `(${e.object_is})` : "" })))));
  }
  const slot = el("p", { class: "timing", text: `Checked in ${z.ms} ms by the ${z.engine}.` });
  const button = el("button", { type: "button", class: "link", onclick: async () => {
    button.disabled = true;
    button.textContent = "Running the OWL 2 RL reasoner (a few seconds)";
    try {
      const v = await api(`/api/verify/${r.id}`);
      button.replaceWith(el("p", {},
        el("span", { class: `chip ${v.agrees_with_structural ? "ok" : "warn"}`,
          text: v.agrees_with_structural ? "OWL 2 RL reasoner agrees" : "OWL 2 RL reasoner disagrees" }),
        ` It inferred: ${v.inferred.join(", ")} (${v.ms} ms).`));
    } catch (problem) {
      button.replaceWith(el("p", { class: "error", text: problem.message }));
    }
  } }, "Cross-check with the OWL 2 RL reasoner");
  body.append(slot, button);
  return el("details", {},
    el("summary", {}, "Ontology check ", el("span", { text: z.conforms ? "the reasoner infers the intended type" : "the reasoner does not infer the intended type" })),
    body);
}

/* ----------------------------------------------------------------- types */
async function loadTypes() {
  const types = await api("/api/types");
  state.loaded.ontology = true;
  const box = $("#types");
  box.replaceChildren();
  for (const t of types) {
    const meta = el("div", { class: "meta" },
      el("span", { class: `chip ${t.supported ? "ok" : "warn"}`, text: t.supported ? "generated by this system" : "not supported" }),
      el("span", { class: "chip plain", text: t.original ? "original nine (2020)" : "added in EO 2.0" }));
    const right = el("div", {});
    right.append(el("p", { class: "definition", text: t.definition || t.short_description || "" }));
    if (!t.definition) right.append(el("p", { class: "muted", text: "EO 3.0.0 has no skos:definition for this class; the sentence above is this project's summary." }));
    if (t.examples.length) right.append(el("h4", { text: "Example questions in the ontology" }), el("ul", {}, t.examples.map((x) => el("li", { text: x }))));
    if (t.conditions.length) {
      right.append(el("h4", { text: "Sufficiency conditions (owl:equivalentClass)" }));
      t.conditions.forEach((c) => right.append(el("div", { class: "axiom", text: c })));
    }
    if (t.unsupported_reason) right.append(el("p", { class: "reason", text: t.unsupported_reason }));
    box.append(el("div", { class: "type" }, el("div", {}, el("h3", { text: t.label }),
      el("p", { class: "muted", text: t.parents.length ? `Subclass of ${t.parents.join(", ")}` : "" }), meta), right));
  }
}

/* --------------------------------------------------- competency questions */
function resultTable(data) {
  if (!data.rows.length) return el("p", { class: "empty", text: "No rows. Session questions need at least one question asked on the Explain tab." });
  return el("div", {}, el("table", { class: "result" },
    el("tr", {}, data.columns.map((c) => el("th", { text: c }))),
    data.rows.map((row) => el("tr", {}, row.map((cell) =>
      el("td", { class: /^-?\d+(\.\d+)?$/.test(cell.text) ? "num" : "", title: cell.iri || null, text: cell.text }))))),
    data.truncated ? el("p", { class: "muted", text: "Only the first 300 rows are shown." }) : null);
}

async function loadCompetencyQuestions() {
  const list = await api("/api/cq");
  state.loaded.cq = true;
  const ul = $("#cq-list");
  ul.replaceChildren();
  for (const q of list) {
    const button = el("button", { type: "button", onclick: () => runCq(q.id, button) },
      el("span", { class: "id", text: q.id }), q.question, el("span", { class: "src", text: q.source }));
    ul.append(el("li", {}, button));
  }
}

async function runCq(id, button) {
  document.querySelectorAll("#cq-list button").forEach((b) => b.removeAttribute("aria-current"));
  button.setAttribute("aria-current", "true");
  const box = $("#cq-result");
  box.replaceChildren(el("p", { class: "muted", text: "Running" }));
  try {
    const r = await api(`/api/cq/${id}`);
    box.replaceChildren(el("h3", { text: `${r.id}. ${r.question}` }), el("p", { class: "muted", text: r.note || r.source }),
      resultTable(r), el("details", {}, el("summary", { text: "SPARQL query" }), el("pre", { class: "code", text: r.sparql })));
  } catch (problem) {
    box.replaceChildren(el("p", { class: "error", text: problem.message }));
  }
}

$("#sparql-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const box = $("#sparql-result");
  box.replaceChildren(el("p", { class: "muted", text: "Running" }));
  try {
    box.replaceChildren(resultTable(await post("/api/sparql", { query: $("#sparql").value })));
  } catch (problem) {
    box.replaceChildren(el("p", { class: "error", text: problem.message }));
  }
});

/* -------------------------------------------------------------- coverage */
async function loadCoverage() {
  const c = await api("/api/coverage");
  const box = $("#coverage");
  box.replaceChildren();
  if (!c.questions) {
    box.append(el("p", { class: "empty", text: "No questions asked yet. Ask some on the Explain tab, then come back." }));
    return;
  }
  box.append(el("p", {}, `${c.questions} questions asked, ${c.answered} answered. The reasoner inferred the intended type for ` +
    `${c.conformance.conforming} of ${c.conformance.checked} explanations.`));
  box.append(el("table", { class: "result" },
    el("tr", {}, ["Explanation type", "System can generate it", "Asked", "Answered", "Not answered"].map((h) => el("th", { text: h }))),
    c.types.map((t) => el("tr", {}, el("td", { text: t.label }),
      el("td", {}, el("span", { class: `chip ${t.supported ? "ok" : "warn"}`, text: t.supported ? "yes" : "no" })),
      el("td", { class: "num", text: t.asked }), el("td", { class: "num", text: t.answered }),
      el("td", { class: "num", text: t.unanswered })))));
  box.append(el("div", { class: "prose" }, el("h2", { text: "Questions the system could not answer" })));
  box.append(resultTable(c.unanswered));
}

/* ----------------------------------------------------------- experiments */
function simpleTable(columns, rows) {
  return el("table", { class: "result" }, el("tr", {}, columns.map((c) => el("th", { text: c }))),
    rows.map((row) => el("tr", {}, row.map((cell, i) => el("td", { class: i > 0 && typeof cell === "number" ? "num" : "", text: cell })))));
}

async function loadExperiments() {
  const box = $("#experiments");
  try {
    const x = await api("/api/experiments");
    state.loaded.experiments = true;
    const pct = (v) => `${(100 * v).toFixed(1)}%`;
    box.replaceChildren(el("div", { class: "exp" },
      el("p", { class: "muted", text: `Run on ${x.meta.generated} with Python ${x.meta.python}; knowledge graph ${x.meta.triples} triples.` }),
      el("h3", { text: "E1. Mapping questions to explanation types" }),
      el("p", { text: `${x.e1.test_size} held-out test questions (${x.e1.per_type} per type), written before the classifiers. Chance level is 1 in 15 (6.7%).` }),
      simpleTable(["Strategy", "Accuracy", "95% CI", "Macro F1", "Answered"],
        x.e1.strategies.map((s) => [s.label, pct(s.accuracy), `${pct(s.ci[0])} to ${pct(s.ci[1])}`, s.macro_f1.toFixed(3), `${s.answered} of ${x.e1.test_size}`])),
      el("h3", { text: "E2. Does the ontology agree with the generated explanations?" }),
      el("p", { text: x.e2.summary }),
      simpleTable(["Intended type", "Explanations", "Intended type inferred", "Reasoners agree", "Types inferred"],
        x.e2.by_type.map((t) => [t.label, t.n, t.conforming, t.agree, t.inferred.join(", ")])),
      el("h3", { text: "E3. Ablation: which components does each type really need?" }),
      el("p", { text: x.e3.summary }),
      simpleTable(["Explanation type", "Component removed", "Still classified as the type?", "Types inferred afterwards"],
        x.e3.rows.map((r) => [r.type, r.removed, r.still ? "yes" : "no", r.inferred.join(", ") || "none"])),
      el("h3", { text: "E4. Competency questions" }),
      simpleTable(["Id", "Question", "Rows", "Check"], x.e4.rows.map((r) => [r.id, r.question, r.rows, r.passed ? "passed" : "failed"])),
      el("h3", { text: "E5. Run time" }),
      simpleTable(["Measure", "Value"], x.e5.rows.map((r) => [r.measure, r.value])),
      el("div", { class: "figures" }, x.figures.map((f) => el("img", { src: `/results/${f}`, alt: f })))));
  } catch (problem) {
    box.replaceChildren(el("p", { class: "empty", text: problem.message }));
  }
}

/* ------------------------------------------------------------------ boot */
(async function boot() {
  try {
    const [status, patients, types] = await Promise.all([api("/api/status"), api("/api/patients"), api("/api/types")]);
    state.status = status;
    types.forEach((t) => { state.types[t.key] = t.label; });
    const total = Object.values(status.triples).reduce((a, b) => a + b, 0);
    $("#triple-count").textContent = `${total} triples, Explanation Ontology ${status.ontology_version.split("/").pop()}`;
    const strategy = $("#strategy");
    for (const name of status.strategies) strategy.append(el("option", { value: name, text: STRATEGY_NAMES[name] || name }));
    strategy.value = "hybrid";
    if (status.llm.configured) {
      $("#verbaliser-label").hidden = false;
      $("#llm-status").textContent = `Language model: ${status.llm.model}`;
    } else {
      $("#llm-status").textContent = "No language model configured; running fully offline.";
    }
    const select = $("#patient-select");
    for (const p of patients) select.append(el("option", { value: p.id, text: p.label }));
    select.addEventListener("change", () => loadPatient(select.value));
    await loadPatient(patients[0].id);
  } catch (problem) {
    $("#ask-error").textContent = `The application could not start: ${problem.message}`;
    $("#ask-error").hidden = false;
  }
})();
