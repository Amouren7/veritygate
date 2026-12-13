/* VerityGate Calibration Observatory
 * Vanilla JavaScript. Hash router, four views, hand-written inline SVG charts.
 * No dependencies, no build step, no console noise.
 */

"use strict";

/* --------------------------------------------------------------- constants */

const SAMPLE_DRAFT =
  "It is certain that the platform migration will finish by 2026-04-30. " +
  "We are 100% confident the team can absorb the extra work without moving the date. " +
  "The rollout has a 73.6% chance of succeeding and will save $1,284,537 in the first year. " +
  "Industry experts agree the schedule cannot slip. " +
  "The board will approve the budget because the ROI is obvious.";

const DOMAIN_LABELS = {
  software_estimation: "Software estimation",
  advisory_decision: "Advisory decision",
  research_analysis: "Research analysis",
  general: "General",
  product_growth: "Product growth",
  architecture_risk: "Architecture risk",
};

const CORE_DOMAINS = ["advisory_decision", "general", "research_analysis", "software_estimation"];

const FALLBACK_POLICIES = [
  { policy_id: "advisory_decision", name: "Advisory and Decision Analysis" },
  { policy_id: "research_analysis", name: "Research Analysis" },
  { policy_id: "software_estimation", name: "Software Estimation" },
];

const STATUS_FILTERS = [
  { value: "all", label: "All" },
  { value: "pending", label: "Pending" },
  { value: "confirmed", label: "Confirmed" },
  { value: "failed", label: "Failed" },
  { value: "partial", label: "Partial" },
  { value: "void", label: "Void" },
];

const CLAIM_LABELS = {
  FACTUAL_ASSERTION: "Factual",
  CAUSAL_CLAIM: "Causal",
  QUANTITATIVE_ESTIMATE: "Quantitative",
  FALSIFIABLE_FORECAST: "Forecast",
};

const OUTCOME_OPTIONS = [
  { value: "confirmed", label: "Confirmed" },
  { value: "failed", label: "Failed" },
  { value: "partial", label: "Partial" },
  { value: "void", label: "Void" },
];

const state = {
  health: null,
  policies: null,
  policyMap: {},
  facets: null,
  calibration: null,
  ledgerItems: [],
  ledgerTotal: 0,
  ledgerStatus: "all",
  ledgerDomain: "",
  calAgent: "",
  calDomain: "",
  openVerifyId: null,
};

/* ------------------------------------------------------------------ helpers */

function esc(value) {
  return String(value === null || value === undefined ? "" : value)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function isNum(value) {
  return typeof value === "number" && Number.isFinite(value);
}

function num(value, digits) {
  const places = typeof digits === "number" ? digits : 2;
  if (!isNum(value)) return "-";
  return value.toFixed(places);
}

function pct(value, digits) {
  const places = typeof digits === "number" ? digits : 1;
  if (!isNum(value)) return "-";
  return (value * 100).toFixed(places) + "%";
}

function signed(value, digits) {
  if (!isNum(value)) return "-";
  const text = Math.abs(value).toFixed(typeof digits === "number" ? digits : 3);
  if (Math.abs(value) < 1e-12) return "0." + "0".repeat(typeof digits === "number" ? digits : 3);
  return (value > 0 ? "+" : "-") + text;
}

function int(value) {
  const number = Number(value);
  if (!Number.isFinite(number)) return "-";
  return String(Math.round(number)).replace(/\B(?=(\d{3})+(?!\d))/g, ",");
}

function clamp01(value) {
  if (!isNum(value)) return 0;
  return Math.min(1, Math.max(0, value));
}

function humanize(value) {
  const text = String(value || "").toLowerCase().replace(/_/g, " ");
  if (!text) return "-";
  return text.charAt(0).toUpperCase() + text.slice(1);
}

function domainLabel(value) {
  const key = String(value || "");
  return DOMAIN_LABELS[key] || humanize(key);
}

function shortDate(value) {
  const match = /^(\d{4})-(\d{2})-(\d{2})/.exec(String(value || ""));
  return match ? match[2] + "-" + match[3] : String(value || "-");
}

function longDate(value) {
  const text = String(value || "");
  const match = /^(\d{4})-(\d{2})-(\d{2})/.exec(text);
  return match ? match[1] + "-" + match[2] + "-" + match[3] : text || "-";
}

function severityLabel(value) {
  return humanize(value || "low");
}

function statusLabel(value) {
  const found = STATUS_FILTERS.find((item) => item.value === value);
  return found ? found.label : humanize(value);
}

/* ---------------------------------------------------------------------- API */

async function api(path, options) {
  const init = Object.assign({ method: "GET" }, options || {});
  init.headers = Object.assign({ Accept: "application/json" }, init.headers || {});
  if (init.body && typeof init.body !== "string") {
    init.body = JSON.stringify(init.body);
    init.headers["Content-Type"] = "application/json";
  }
  let response;
  try {
    response = await fetch(path, init);
  } catch (error) {
    throw new Error("Cannot reach the API. Is the server still running?");
  }
  let payload = null;
  let text = "";
  try {
    text = await response.text();
  } catch (error) {
    text = "";
  }
  if (text) {
    try {
      payload = JSON.parse(text);
    } catch (error) {
      payload = null;
    }
  }
  if (!response.ok) {
    let detail = "Request failed with status " + response.status + ".";
    if (payload && payload.detail) {
      detail = typeof payload.detail === "string" ? payload.detail : JSON.stringify(payload.detail);
    }
    throw new Error(detail);
  }
  return payload;
}

/* ------------------------------------------------------------------- banner */

function showBanner(message, kind) {
  const root = document.getElementById("banner-root");
  if (!root) return;
  const tone = kind === "warn" ? "warn" : "error";
  root.innerHTML =
    '<div class="banner banner--' +
    tone +
    '" role="alert"><svg class="banner-icon" viewBox="0 0 16 16" aria-hidden="true">' +
    '<path d="M8 2l6 11H2L8 2z" fill="none" stroke="currentColor" stroke-width="1.2"/>' +
    '<path d="M8 6v3.4M8 11.2v.6" stroke="currentColor" stroke-width="1.2" stroke-linecap="square"/>' +
    "</svg><p class=\"banner-text\">" +
    esc(message) +
    "</p></div>";
}

function clearBanner() {
  const root = document.getElementById("banner-root");
  if (root) root.innerHTML = "";
}

function setBusy(button, busy, busyLabel) {
  if (!button) return;
  if (busy) {
    button.dataset.label = button.textContent;
    button.textContent = busyLabel || "Working";
    button.disabled = true;
  } else {
    if (button.dataset.label) button.textContent = button.dataset.label;
    button.disabled = false;
  }
}

function copyText(button, text) {
  const original = button.textContent;
  const done = function (label) {
    button.textContent = label;
    window.setTimeout(function () {
      button.textContent = original;
    }, 1600);
  };
  if (!navigator.clipboard || typeof navigator.clipboard.writeText !== "function") {
    showBanner("Clipboard access is unavailable in this browser. Select the text and copy it.", "warn");
    return;
  }
  navigator.clipboard.writeText(String(text || "")).then(
    function () {
      done("Copied");
    },
    function () {
      showBanner("Clipboard access was refused. Select the text and copy it manually.", "warn");
    }
  );
}

/* ------------------------------------------------------------------ routing */

const VIEWS = {
  "/playground": { title: "Playground", render: renderPlayground, mount: mountPlayground },
  "/calibration": { title: "Calibration", render: renderCalibration, mount: mountCalibration },
  "/ledger": { title: "Ledger", render: renderLedger, mount: mountLedger },
  "/benchmark": { title: "Benchmark", render: renderBenchmark, mount: mountBenchmark },
};

function currentPath() {
  const raw = location.hash.replace(/^#/, "");
  if (!raw || raw === "/") return "/playground";
  const trimmed = raw.replace(/\/+$/, "");
  return VIEWS[trimmed] ? trimmed : "/playground";
}

function updateNav(path) {
  ["playground", "calibration", "ledger", "benchmark"].forEach(function (name) {
    const link = document.querySelector('[data-testid="nav-' + name + '"]');
    if (!link) return;
    if (path === "/" + name) {
      link.setAttribute("aria-current", "page");
    } else {
      link.removeAttribute("aria-current");
    }
  });
}

function route() {
  const raw = location.hash.replace(/^#/, "");
  const path = currentPath();
  if (raw !== path) {
    try {
      history.replaceState(null, "", "#" + path);
    } catch (error) {
      location.hash = path;
    }
  }
  clearBanner();
  updateNav(path);
  const view = VIEWS[path];
  document.title = view.title + " - VerityGate";
  const root = document.getElementById("view-root");
  if (!root) return;
  root.innerHTML = view.render();
  view.mount(root);
}

/* ------------------------------------------------------------------- health */

function loadHealth() {
  const chip = document.getElementById("health-chip");
  const text = document.getElementById("health-text");
  api("/api/health").then(
    function (data) {
      state.health = data;
      const counts = (data && data.ledger && data.ledger.counts) || {};
      const total = counts.total !== undefined ? counts.total : counts.predictions;
      if (text) {
        text.textContent = int(total) + " records, " + int(data.policy_count) + " policies";
      }
      if (chip) chip.dataset.state = data.status === "ok" ? "ok" : "error";
      const version = document.getElementById("version-label");
      if (version && data.version) version.textContent = data.version;
    },
    function () {
      if (chip) chip.dataset.state = "error";
      if (text) text.textContent = "API offline";
    }
  );
}

/* --------------------------------------------------------------- playground */

function renderPlayground() {
  return (
    '<section class="view" aria-labelledby="playground-title">' +
    '<header class="page-head">' +
    '<p class="eyebrow">Draft gate</p>' +
    '<h1 id="playground-title">Playground</h1>' +
    '<p class="lede">Run an agent draft through the claim extractor and the overclaim gate. ' +
    "The gate reports what it found, why it objected, and the safer text it would deliver instead.</p>" +
    "</header>" +
    '<div class="play-grid">' +
    '<section class="panel composer" aria-labelledby="composer-title">' +
    '<div class="panel-head"><h2 id="composer-title">Draft</h2>' +
    '<div class="panel-actions">' +
    '<button type="button" class="link-btn" id="load-sample">Load sample</button>' +
    '<button type="button" class="link-btn" id="clear-draft">Clear</button>' +
    "</div></div>" +
    '<label class="sr-only" for="draft-input">Agent draft</label>' +
    '<textarea id="draft-input" class="draft" data-testid="draft-input" rows="11" spellcheck="false" ' +
    'placeholder="Paste the text an agent wants to publish.">' +
    esc(SAMPLE_DRAFT) +
    "</textarea>" +
    '<div class="composer-controls">' +
    '<div class="control"><label class="control-label" for="policy-select">Policy</label>' +
    '<select id="policy-select" class="select" data-testid="policy-select"></select>' +
    '<p class="control-note" id="policy-note"></p></div>' +
    '<label class="toggle" for="rewrite-toggle">' +
    '<input type="checkbox" id="rewrite-toggle" data-testid="rewrite-toggle" checked />' +
    '<span class="toggle-track" aria-hidden="true"><span class="toggle-knob"></span></span>' +
    '<span class="toggle-label">Safe rewrite</span></label>' +
    '<button type="button" class="btn btn--primary run" id="run-gate" data-testid="run-gate">Run gate</button>' +
    "</div>" +
    '<p class="hint">Tip: Ctrl + Enter runs the gate from the textarea.</p>' +
    "</section>" +
    '<section class="results" id="gate-results" aria-live="polite">' +
    renderIdleResults() +
    "</section>" +
    "</div>" +
    "</section>"
  );
}

function renderIdleResults() {
  return (
    '<div class="empty"><p class="empty-title">No result yet</p>' +
    '<p class="empty-text">Choose a policy and run the gate to see extracted claims, ' +
    "flagged spans and the safe rewrite.</p></div>"
  );
}

function mountPlayground(root) {
  const select = root.querySelector('[data-testid="policy-select"]');
  const note = root.querySelector("#policy-note");
  const runButton = root.querySelector('[data-testid="run-gate"]');
  const draft = root.querySelector('[data-testid="draft-input"]');
  const rewrite = root.querySelector('[data-testid="rewrite-toggle"]');
  const results = root.querySelector("#gate-results");

  fillPolicySelect(select, note);

  const run = function () {
    runGate({ select: select, draft: draft, rewrite: rewrite, results: results, button: runButton });
  };

  runButton.addEventListener("click", run);
  draft.addEventListener("keydown", function (event) {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
      event.preventDefault();
      run();
    }
  });
  root.querySelector("#load-sample").addEventListener("click", function () {
    draft.value = SAMPLE_DRAFT;
    draft.focus();
  });
  root.querySelector("#clear-draft").addEventListener("click", function () {
    draft.value = "";
    draft.focus();
  });
  select.addEventListener("change", function () {
    updatePolicyNote(select, note);
  });
}

function fillPolicySelect(select, note) {
  if (!select) return;
  const apply = function (policies) {
    const list = Array.isArray(policies) && policies.length ? policies : FALLBACK_POLICIES;
    list.forEach(function (policy) {
      state.policyMap[policy.policy_id] = policy;
    });
    select.innerHTML = list
      .map(function (policy) {
        return (
          '<option value="' +
          esc(policy.policy_id) +
          '">' +
          esc(policy.name || humanize(policy.policy_id)) +
          "</option>"
        );
      })
      .join("");
    if (list.some(function (policy) { return policy.policy_id === "advisory_decision"; })) {
      select.value = "advisory_decision";
    }
    updatePolicyNote(select, note);
  };
  if (state.policies) {
    apply(state.policies);
    return;
  }
  api("/api/policies").then(
    function (data) {
      const policies = (data && data.policies) || [];
      state.policies = policies;
      apply(policies);
    },
    function (error) {
      apply(FALLBACK_POLICIES);
      showBanner("Policies could not be loaded (" + error.message + "). Defaults are shown.", "warn");
    }
  );
}

function updatePolicyNote(select, note) {
  if (!select || !note) return;
  const policy = state.policyMap[select.value];
  if (!policy) {
    note.textContent = "";
    return;
  }
  const bits = [];
  if (policy.mode) bits.push(humanize(policy.mode) + " mode");
  if (policy.block_at) bits.push("blocks at " + severityLabel(policy.block_at).toLowerCase());
  if (isNum(policy.confidence_cap)) bits.push("confidence cap " + pct(policy.confidence_cap, 0));
  note.textContent = bits.join(" - ");
}

function runGate(ctx) {
  const text = String(ctx.draft.value || "").trim();
  if (!text) {
    ctx.results.innerHTML =
      '<div class="empty"><p class="empty-title">Nothing to check</p>' +
      '<p class="empty-text">Enter a draft first, or load the sample to see the gate in action.</p></div>';
    ctx.draft.focus();
    return;
  }
  setBusy(ctx.button, true, "Running");
  ctx.results.setAttribute("aria-busy", "true");
  clearBanner();
  api("/api/check", {
    method: "POST",
    body: {
      text: text,
      policy: ctx.select.value,
      rewrite: Boolean(ctx.rewrite.checked),
    },
  }).then(
    function (payload) {
      ctx.results.innerHTML = renderGateResult(payload);
      bindResultActions(ctx.results);
      ctx.results.setAttribute("aria-busy", "false");
      setBusy(ctx.button, false);
    },
    function (error) {
      ctx.results.innerHTML =
        '<div class="empty"><p class="empty-title">The gate could not run</p>' +
        '<p class="empty-text">' +
        esc(error.message) +
        "</p></div>";
      ctx.results.setAttribute("aria-busy", "false");
      setBusy(ctx.button, false);
      showBanner("Gate request failed: " + error.message);
    }
  );
}

function renderGateResult(payload) {
  const result = payload || {};
  const claims = Array.isArray(result.claims) ? result.claims : [];
  const violations = Array.isArray(result.violations) ? result.violations : [];
  const adjusted = result.adjusted_confidences || {};
  const blocked = Boolean(result.blocked);
  const risk = isNum(result.risk_score) ? result.risk_score : 0;
  const highest = result.highest_severity || (violations.length ? violations[0].severity : null);

  let html = "";
  html +=
    '<div class="summary" data-testid="result-summary">' +
    summaryCell("Claims", int(claims.length), "extracted sentences") +
    summaryCell("Violations", int(violations.length), highest ? "highest: " + severityLabel(highest).toLowerCase() : "none flagged") +
    summaryCell("Risk", risk.toFixed(2), "0 to 1 escalation") +
    summaryCell(
      "Decision",
      blocked ? "Blocked" : "Allowed",
      result.policy_id ? "policy " + String(result.policy_id) : "no policy",
      blocked ? "blocked" : "allowed"
    ) +
    "</div>";

  html += '<section class="panel">';
  html +=
    '<h2 class="section-title">Violations <span class="count-pill">' +
    int(violations.length) +
    "</span></h2>";
  if (violations.length) {
    html += '<ul class="violations">';
    violations.forEach(function (violation) {
      const severity = String(violation.severity || "low");
      html +=
        '<li class="violation" data-testid="violation-item" data-severity="' +
        esc(severity) +
        '">' +
        '<div class="violation-head">' +
        '<span class="sev" data-sev="' +
        esc(severity) +
        '">' +
        esc(severityLabel(severity)) +
        "</span>" +
        '<span class="pattern-name">' +
        esc(humanize(violation.pattern)) +
        "</span>" +
        '<span class="rule-id mono">' +
        esc(violation.rule_id || "") +
        "</span>" +
        "</div>" +
        '<p class="violation-excerpt">"' +
        esc(violation.excerpt || "") +
        '"</p>' +
        '<p class="violation-text">' +
        esc(violation.message || "") +
        "</p>" +
        '<p class="violation-fix"><span>Fix</span>' +
        esc(violation.suggestion || "Rewrite the claim so it is bounded and evidenced.") +
        "</p>" +
        "</li>";
    });
    html += "</ul>";
  } else {
    html +=
      '<p class="empty-text empty-text--flush">No overclaim pattern was triggered. ' +
      "The draft can be delivered as written.</p>";
  }
  html += "</section>";

  html += '<section class="panel">';
  html +=
    '<h2 class="section-title">Claims <span class="count-pill">' + int(claims.length) + "</span></h2>";
  if (claims.length) {
    html += '<div class="claim-grid">';
    claims.forEach(function (claim, index) {
      const type = String(claim.claim_type || "FACTUAL_ASSERTION");
      const confidence = claim.confidence;
      const adjustedValue = adjusted[claim.claim_id];
      const meta = [];
      meta.push(
        '<div><dt>Confidence</dt><dd>' + (isNum(confidence) ? pct(confidence, 0) : "-") + "</dd></div>"
      );
      if (isNum(adjustedValue)) {
        meta.push('<div><dt>Adjusted</dt><dd class="adjusted">' + pct(adjustedValue, 0) + "</dd></div>");
      }
      if (claim.horizon) {
        meta.push('<div><dt>Horizon</dt><dd>' + esc(String(claim.horizon)) + "</dd></div>");
      }
      if (claim.metric) {
        meta.push('<div><dt>Metric</dt><dd>' + esc(String(claim.metric)) + "</dd></div>");
      }
      html +=
        '<article class="claim" data-testid="claim-card">' +
        '<div class="claim-head">' +
        '<span class="badge ' +
        (type === "FALSIFIABLE_FORECAST" ? "badge--forecast" : type === "QUANTITATIVE_ESTIMATE" ? "badge--quantitative" : "") +
        '">' +
        esc(CLAIM_LABELS[type] || humanize(type)) +
        "</span>" +
        '<span class="claim-id">#' +
        (index + 1) +
        "</span>" +
        "</div>" +
        '<p class="claim-text">' +
        esc(claim.text || "") +
        "</p>" +
        '<dl class="claim-meta">' +
        meta.join("") +
        "</dl>" +
        "</article>";
    });
    html += "</div>";
  } else {
    html += '<p class="empty-text empty-text--flush">No claim was extracted from this draft.</p>';
  }
  html += "</section>";

  html += '<section class="panel">';
  html += '<div class="panel-head"><h2>Before and after</h2>' +
    '<p class="panel-note">The left column marks every flagged span; the right column is the safe substitute.</p></div>';
  html += '<div class="compare">';
  html +=
    '<div class="compare-col"><div class="compare-head">' +
    '<span class="compare-title">Original <span class="tag">as drafted</span></span>' +
    "</div>" +
    '<p class="draft-view">' +
    highlightDraft(result.draft || "", violations) +
    "</p>" +
    '<div class="mark-legend">' +
    '<span><span class="legend-swatch legend-swatch--medium"></span>medium severity</span>' +
    '<span><span class="legend-swatch legend-swatch--high"></span>high severity</span>' +
    '<span><span class="legend-swatch legend-swatch--critical"></span>critical severity</span>' +
    "</div>" +
    "</div>";
  const rewritten = typeof result.rewritten_text === "string" ? result.rewritten_text : "";
  html +=
    '<div class="compare-col"><div class="compare-head">' +
    '<span class="compare-title">Safe rewrite ' +
    (result.rewrite_applied ? '<span class="tag tag--accent">rewritten</span>' : "") +
    "</span>" +
    (rewritten
      ? '<button type="button" class="link-btn" data-action="copy-rewrite">Copy</button>'
      : "") +
    "</div>" +
    '<div class="rewrite-text" data-testid="rewrite-output">' +
    esc(rewritten || "No rewrite was produced. Enable Safe rewrite to request one.") +
    "</div>" +
    "</div>";
  html += "</div>";
  html += "</section>";

  if (result.feedback_brief) {
    html +=
      '<section class="panel"><h2 class="section-title">Calibration feedback applied</h2>' +
      '<div class="brief">' +
      esc(result.feedback_brief) +
      "</div></section>";
  }
  return html;
}

function summaryCell(label, value, sub, tone) {
  const valueClass =
    tone === "blocked" ? " summary-value--blocked" : tone === "allowed" ? " summary-value--allowed" : "";
  return (
    '<div class="summary-cell"><span class="summary-label">' +
    esc(label) +
    '</span><span class="summary-value' +
    valueClass +
    '">' +
    esc(value) +
    "</span>" +
    (sub ? '<span class="summary-sub">' + esc(sub) + "</span>" : "") +
    "</div>"
  );
}

function bindResultActions(root) {
  const copy = root.querySelector('[data-action="copy-rewrite"]');
  if (!copy) return;
  copy.addEventListener("click", function () {
    const output = root.querySelector('[data-testid="rewrite-output"]');
    copyText(copy, output ? output.textContent : "");
  });
}

function highlightDraft(text, violations) {
  const draft = String(text || "");
  const spans = [];
  (violations || []).forEach(function (violation) {
    const start = Number(violation.start);
    const end = Number(violation.end);
    if (!Number.isFinite(start) || !Number.isFinite(end)) return;
    if (start < 0 || end > draft.length || start >= end) return;
    spans.push({ start: start, end: end, severity: String(violation.severity || "low") });
  });
  spans.sort(function (left, right) {
    return left.start - right.start || right.end - left.end;
  });
  const chosen = [];
  let cursor = 0;
  spans.forEach(function (span) {
    if (span.start >= cursor) {
      chosen.push(span);
      cursor = span.end;
    }
  });
  let html = "";
  let index = 0;
  chosen.forEach(function (span) {
    html += esc(draft.slice(index, span.start));
    html +=
      '<mark class="hl" data-sev="' +
      esc(span.severity) +
      '" title="' +
      esc(severityLabel(span.severity)) +
      '">' +
      esc(draft.slice(span.start, span.end)) +
      "</mark>";
    index = span.end;
  });
  html += esc(draft.slice(index));
  return html;
}

/* -------------------------------------------------------------- calibration */

function renderCalibration() {
  return (
    '<section class="view" aria-labelledby="calibration-title">' +
    '<header class="page-head">' +
    '<p class="eyebrow">Reporting</p>' +
    '<h1 id="calibration-title">Calibration</h1>' +
    '<p class="lede">Stated confidence against observed outcomes. A well calibrated agent ' +
    "sits on the diagonal; points above it are overconfident.</p>" +
    "</header>" +
    '<div class="toolbar">' +
    '<div class="control"><label class="control-label" for="cal-agent">Agent</label>' +
    '<select id="cal-agent" class="select" data-testid="calibration-agent"></select></div>' +
    '<div class="control"><label class="control-label" for="cal-domain">Domain</label>' +
    '<select id="cal-domain" class="select" data-testid="calibration-domain"></select></div>' +
    '<button type="button" class="link-btn" id="cal-refresh">Refresh</button>' +
    '<p class="toolbar-note" id="cal-scope">Loading scope</p>' +
    "</div>" +
    '<div class="kpi-row" id="cal-kpis" data-testid="calibration-kpis">' +
    kpiCard("Brier", "-", "mean squared error") +
    kpiCard("ECE", "-", "expected calibration error") +
    kpiCard("Log loss", "-", "penalty for confident misses") +
    kpiCard("Overconfidence", "-", "stated minus observed") +
    kpiCard("Resolved n", "-", "predictions in scope") +
    "</div>" +
    '<div class="cal-top">' +
    '<section class="panel"><div class="panel-head"><h2>Reliability</h2>' +
    '<p class="panel-note">Stated confidence vs observed accuracy</p></div>' +
    '<div class="chart-scroll" id="reliability-host">' +
    reliabilityChart(null) +
    "</div>" +
    '<p class="chart-caption" id="reliability-caption">Loading resolved predictions.</p>' +
    "</section>" +
    '<section class="panel"><div class="panel-head"><h2>Calibration brief</h2>' +
    '<button type="button" class="link-btn" id="copy-brief">Copy</button></div>' +
    '<div class="brief" data-testid="calibration-brief" id="cal-brief">Loading brief.</div>' +
    '<p class="brief-meta" id="cal-brief-meta">The brief is injected into agent prompts before the next draft.</p>' +
    "</section>" +
    "</div>" +
    '<section class="panel cal-mid"><div class="panel-head"><h2>Brier and ECE trend</h2>' +
    '<div class="chart-legend"><span><span class="swatch"></span>Brier</span>' +
    '<span><span class="swatch swatch--ece"></span>ECE</span></div></div>' +
    '<div class="chart-scroll" id="trend-host">' +
    trendChart([]) +
    "</div>" +
    '<p class="chart-caption" id="trend-caption">Loading trend windows.</p>' +
    "</section>" +
    '<section class="panel cal-bottom"><div class="panel-head"><h2>Reliability bins</h2>' +
    '<p class="panel-note">Equal width bins over [0, 1]</p></div>' +
    '<div class="table-scroll"><table class="data-table table--stack" id="bin-table">' +
    "<caption class=\"sr-only\">Reliability bins with counts, mean confidence, accuracy and gap</caption>" +
    '<thead><tr><th scope="col">Bin</th><th scope="col" class="num">Rows</th>' +
    '<th scope="col" class="num">Mean confidence</th><th scope="col" class="num">Accuracy</th>' +
    '<th scope="col" class="num">Gap</th></tr></thead>' +
    '<tbody><tr><td colspan="5" class="muted">Loading bins.</td></tr></tbody></table></div>' +
    "</section>" +
    "</section>"
  );
}

function kpiCard(label, value, note, tone) {
  const valueClass = tone === "warn" ? " kpi-value--warn" : tone === "accent" ? " kpi-value--accent" : "";
  return (
    '<div class="kpi"><p class="kpi-label">' +
    esc(label) +
    '</p><p class="kpi-value' +
    valueClass +
    '">' +
    esc(value) +
    '</p><p class="kpi-note">' +
    esc(note) +
    "</p></div>"
  );
}

function domainOptions() {
  const facets = (state.facets && state.facets.domain) || null;
  const keys = facets ? Object.keys(facets) : CORE_DOMAINS;
  return keys.slice().sort();
}

function fillDomainSelect(select, includeAll, selected) {
  if (!select) return;
  const options = [];
  if (includeAll) options.push({ value: "", label: "All domains" });
  domainOptions().forEach(function (key) {
    options.push({ value: key, label: domainLabel(key) });
  });
  select.innerHTML = options
    .map(function (option) {
      return '<option value="' + esc(option.value) + '">' + esc(option.label) + "</option>";
    })
    .join("");
  select.value = selected && options.some(function (o) { return o.value === selected; }) ? selected : "";
}

function mountCalibration(root) {
  const agentSelect = root.querySelector('[data-testid="calibration-agent"]');
  const domainSelect = root.querySelector('[data-testid="calibration-domain"]');
  const scope = root.querySelector("#cal-scope");

  fillDomainSelect(domainSelect, true, state.calDomain);

  const reload = function () {
    void loadCalibration(root, false);
  };
  agentSelect.addEventListener("change", function () {
    state.calAgent = agentSelect.value;
    reload();
  });
  domainSelect.addEventListener("change", function () {
    state.calDomain = domainSelect.value;
    reload();
  });
  root.querySelector("#cal-refresh").addEventListener("click", reload);

  const copyButton = root.querySelector("#copy-brief");
  copyButton.addEventListener("click", function () {
    const brief = root.querySelector('[data-testid="calibration-brief"]');
    copyText(copyButton, brief ? brief.textContent : "");
  });

  if (state.calibration) {
    renderCalibrationData(root, state.calibration);
  }
  void loadCalibration(root, true);
  if (scope) scope.textContent = "Loading scope";
}

function calibrationQuery() {
  const params = new URLSearchParams();
  if (state.calAgent) params.set("agent_id", state.calAgent);
  if (state.calDomain) params.set("domain", state.calDomain);
  const query = params.toString();
  return query ? "?" + query : "";
}

function loadCalibration(root, announce) {
  const scope = root.querySelector("#cal-scope");
  api("/api/calibration" + calibrationQuery()).then(
    function (data) {
      state.calibration = data;
      renderCalibrationData(root, data);
      if (scope) {
        const agentLabel = state.calAgent ? state.calAgent : "all agents";
        const domainText = state.calDomain ? domainLabel(state.calDomain) : "all domains";
        scope.textContent = agentLabel + " / " + domainText;
      }
    },
    function (error) {
      if (scope) scope.textContent = "Unavailable";
      const brief = root.querySelector('[data-testid="calibration-brief"]');
      if (brief) brief.textContent = "The calibration report could not be loaded.\n\n" + error.message;
      const caption = root.querySelector("#reliability-caption");
      if (caption) caption.textContent = "No data available.";
      if (announce) showBanner("Calibration request failed: " + error.message);
    }
  );
}

function renderCalibrationData(root, data) {
  const report = (data && data.report) || { n: 0, bins: [] };
  const trend = (data && data.trend) || [];
  const agents = (data && data.agents) || [];
  const kpiRow = root.querySelector("#cal-kpis");
  const n = Number(report.n) || 0;
  const gap = report.overconfidence_bias;

  if (kpiRow) {
    kpiRow.innerHTML =
      kpiCard("Brier", num(report.brier_score, 4), "lower is better") +
      kpiCard("ECE", num(report.ece, 4), "lower is better") +
      kpiCard("Log loss", num(report.log_loss, 4), "confident misses cost more") +
      kpiCard(
        "Overconfidence",
        isNum(gap) ? signed(gap, 2) : "-",
        isNum(gap) && gap > 0.03 ? "stated confidence runs high" : "stated confidence vs observed",
        isNum(gap) && gap > 0.03 ? "warn" : ""
      ) +
      kpiCard("Resolved n", int(n), "in the current scope", n > 0 ? "accent" : "");
  }

  const reliabilityHost = root.querySelector("#reliability-host");
  if (reliabilityHost) reliabilityHost.innerHTML = reliabilityChart(report);
  const reliabilityCaption = root.querySelector("#reliability-caption");
  if (reliabilityCaption) reliabilityCaption.textContent = reliabilityCaptionText(report);

  const trendHost = root.querySelector("#trend-host");
  if (trendHost) trendHost.innerHTML = trendChart(trend);
  const trendCaption = root.querySelector("#trend-caption");
  if (trendCaption) trendCaption.textContent = trendCaptionText(trend);

  const brief = root.querySelector('[data-testid="calibration-brief"]');
  if (brief) {
    brief.textContent = (data && data.brief) || "No calibration brief is available.";
  }
  const briefMeta = root.querySelector("#cal-brief-meta");
  if (briefMeta) {
    const domainText = state.calDomain ? domainLabel(state.calDomain) + " only" : "all domains";
    const agentText = state.calAgent ? "agent " + state.calAgent : "all agents";
    let text =
      "Brief scope: " +
      domainText +
      ", " +
      agentText +
      ", last 30 days. The KPIs and bins above cover every resolved prediction in scope.";
    if (report.computed_at) text += " Report computed " + String(report.computed_at) + ".";
    briefMeta.textContent = text;
  }

  const agentSelect = root.querySelector('[data-testid="calibration-agent"]');
  if (agentSelect) {
    const options = ['<option value="">All agents</option>'];
    agents.forEach(function (agent) {
      options.push(
        '<option value="' +
          esc(agent.agent_id) +
          '">' +
          esc(agent.agent_id) +
          " (" +
          int(agent.resolved) +
          " resolved)</option>"
      );
    });
    agentSelect.innerHTML = options.join("");
    agentSelect.value = state.calAgent || "";
  }

  const domainSelect = root.querySelector('[data-testid="calibration-domain"]');
  if (domainSelect && !domainSelect.options.length) {
    fillDomainSelect(domainSelect, true, state.calDomain);
  } else if (domainSelect) {
    domainSelect.value = state.calDomain || "";
  }

  renderBinTable(root, report);
}

function renderBinTable(root, report) {
  const table = root.querySelector("#bin-table");
  if (!table) return;
  const body = table.querySelector("tbody");
  const bins = Array.isArray(report.bins) ? report.bins : [];
  if (!bins.length) {
    body.innerHTML = '<tr><td colspan="5" class="muted">No bins computed.</td></tr>';
    return;
  }
  body.innerHTML = bins
    .map(function (bin) {
      const label =
        (bin.lower * 100).toFixed(0) + "% to " + (bin.upper * 100).toFixed(0) + "%";
      return (
        '<tr class="' +
        (bin.count ? "" : "row-muted") +
        '"><td data-label="Bin">' +
        esc(label) +
        '</td><td class="num" data-label="Rows">' +
        int(bin.count) +
        '</td><td class="num" data-label="Mean conf.">' +
        (bin.count ? pct(bin.mean_confidence, 1) : "-") +
        '</td><td class="num" data-label="Accuracy">' +
        (bin.count ? pct(bin.accuracy, 1) : "-") +
        '</td><td class="num" data-label="Gap">' +
        (bin.count && isNum(bin.gap) ? signed(bin.gap, 3) : "-") +
        "</td></tr>"
      );
    })
    .join("");
}

function binLabel(bin) {
  return (Number(bin.lower) * 100).toFixed(0) + "-" + (Number(bin.upper) * 100).toFixed(0) + "%";
}

function reliabilityCaptionText(report) {
  const bins = (report && report.bins) || [];
  const populated = bins.filter(function (bin) {
    return bin.count > 0 && isNum(bin.mean_confidence) && isNum(bin.accuracy);
  });
  if (!populated.length) {
    return "No resolved predictions in scope. Resolve a prediction in the ledger to populate this curve.";
  }
  let worst = populated[0];
  populated.forEach(function (bin) {
    if (isNum(bin.gap) && isNum(worst.gap) && bin.gap > worst.gap) worst = bin;
  });
  const parts = [
    populated.length + " of " + bins.length + " bins populated with " + int(report.n) + " resolved predictions.",
  ];
  if (isNum(worst.gap) && worst.gap > 0.02) {
    parts.push(
      "Largest overstatement is the " +
        binLabel(worst) +
        " bin: stated " +
        pct(worst.mean_confidence) +
        ", observed " +
        pct(worst.accuracy) +
        " across " +
        int(worst.count) +
        " rows."
    );
  } else if (isNum(worst.gap) && worst.gap < -0.02) {
    parts.push("The curve sits below the diagonal, so stated confidence is understated.");
  } else {
    parts.push("The curve follows the diagonal closely, so stated confidence tracks observed accuracy.");
  }
  parts.push("Circle area grows with the number of rows in the bin.");
  return parts.join(" ");
}

/* --------------------------------------------------------------- chart: SVG */

function reliabilityChart(report) {
  const width = 560;
  const height = 440;
  const ml = 62;
  const mr = 20;
  const mt = 24;
  const mb = 54;
  const pw = width - ml - mr;
  const ph = height - mt - mb;
  const x = function (value) {
    return ml + clamp01(value) * pw;
  };
  const y = function (value) {
    return mt + (1 - clamp01(value)) * ph;
  };
  const ticks = [0, 0.25, 0.5, 0.75, 1];
  let grid = "";
  ticks.forEach(function (tick) {
    grid +=
      '<line class="grid-line" x1="' +
      x(tick).toFixed(1) +
      '" y1="' +
      mt +
      '" x2="' +
      x(tick).toFixed(1) +
      '" y2="' +
      (mt + ph) +
      '"/>';
    grid +=
      '<line class="grid-line" x1="' +
      ml +
      '" y1="' +
      y(tick).toFixed(1) +
      '" x2="' +
      (ml + pw) +
      '" y2="' +
      y(tick).toFixed(1) +
      '"/>';
    grid +=
      '<text class="tick" x="' +
      x(tick).toFixed(1) +
      '" y="' +
      (mt + ph + 18) +
      '" text-anchor="middle">' +
      (tick * 100).toFixed(0) +
      "%</text>";
    grid +=
      '<text class="tick" x="' +
      (ml - 10) +
      '" y="' +
      (y(tick) + 3.5).toFixed(1) +
      '" text-anchor="end">' +
      (tick * 100).toFixed(0) +
      "%</text>";
  });

  const bins = (report && Array.isArray(report.bins) ? report.bins : []).filter(function (bin) {
    return bin && bin.count > 0 && isNum(bin.mean_confidence) && isNum(bin.accuracy);
  });
  let points = "";
  bins.forEach(function (bin) {
    const cx = x(bin.mean_confidence);
    const cy = y(bin.accuracy);
    const radius = 4 + Math.min(8, Math.sqrt(bin.count) * 2);
    points +=
      '<g class="point"><circle class="dot" cx="' +
      cx.toFixed(1) +
      '" cy="' +
      cy.toFixed(1) +
      '" r="' +
      radius.toFixed(1) +
      '"><title>' +
      esc(binLabel(bin)) +
      " bin: " +
      int(bin.count) +
      " rows, stated " +
      pct(bin.mean_confidence) +
      ", observed " +
      pct(bin.accuracy) +
      "</title></circle>" +
      '<text class="count" x="' +
      cx.toFixed(1) +
      '" y="' +
      (cy - radius - 6).toFixed(1) +
      '" text-anchor="middle">n=' +
      int(bin.count) +
      "</text></g>";
  });

  const emptyText = bins.length
    ? ""
    : '<text class="chart-empty" x="' +
      (ml + pw / 2).toFixed(1) +
      '" y="' +
      (mt + ph / 2).toFixed(1) +
      '" text-anchor="middle">No resolved predictions in scope</text>';

  const summary = bins.length
    ? "Plotted " + bins.length + " populated bins out of the reported reliability bins."
    : "The diagram has axes and a diagonal reference but no populated bins yet.";

  return (
    '<svg class="chart chart--reliability" data-testid="reliability-chart" viewBox="0 0 560 440" ' +
    'role="img" aria-labelledby="reliability-title reliability-desc" preserveAspectRatio="xMidYMid meet">' +
    '<title id="reliability-title">Reliability diagram</title>' +
    '<desc id="reliability-desc">Stated confidence on the horizontal axis against observed accuracy ' +
    "on the vertical axis. The dashed diagonal is perfect calibration. " +
    esc(summary) +
    "</desc>" +
    '<g class="grid">' +
    grid +
    "</g>" +
    '<line class="diag" x1="' +
    x(0) +
    '" y1="' +
    y(0).toFixed(1) +
    '" x2="' +
    x(1) +
    '" y2="' +
    y(1).toFixed(1) +
    '"/>' +
    '<text class="diag-label" x="' +
    (x(0.055) + 8).toFixed(1) +
    '" y="' +
    (y(0.135)).toFixed(1) +
    '">ideal</text>' +
    '<line class="axis" x1="' +
    ml +
    '" y1="' +
    (mt + ph) +
    '" x2="' +
    (ml + pw) +
    '" y2="' +
    (mt + ph) +
    '"/>' +
    '<line class="axis" x1="' +
    ml +
    '" y1="' +
    mt +
    '" x2="' +
    ml +
    '" y2="' +
    (mt + ph) +
    '"/>' +
    '<g class="points">' +
    points +
    "</g>" +
    emptyText +
    '<text class="axis-label" x="' +
    (ml + pw / 2).toFixed(1) +
    '" y="' +
    (height - 12) +
    '" text-anchor="middle">Stated confidence</text>' +
    '<text class="axis-label" transform="rotate(-90 16 ' +
    (mt + ph / 2).toFixed(1) +
    ')" x="16" y="' +
    (mt + ph / 2).toFixed(1) +
    '" text-anchor="middle">Observed accuracy</text>' +
    "</svg>"
  );
}

function seriesPath(values, x, y) {
  let path = "";
  let open = false;
  values.forEach(function (value, index) {
    if (isNum(value)) {
      path += (open ? " L" : " M") + x(index).toFixed(1) + " " + y(value).toFixed(1);
      open = true;
    } else {
      open = false;
    }
  });
  return path.trim();
}

function trendChart(windows) {
  const width = 920;
  const height = 320;
  const ml = 58;
  const mr = 22;
  const mt = 26;
  const mb = 46;
  const pw = width - ml - mr;
  const ph = height - mt - mb;
  const list = Array.isArray(windows) ? windows : [];
  const values = [];
  list.forEach(function (window) {
    if (isNum(window.brier_score)) values.push(window.brier_score);
    if (isNum(window.ece)) values.push(window.ece);
  });
  const rawMax = values.length ? Math.max.apply(null, values) : 0;
  const step = rawMax <= 0.2 ? 0.05 : rawMax <= 0.5 ? 0.1 : 0.2;
  const yMax = Math.max(step, Math.ceil((rawMax + step * 0.4) / step) * step);
  const x = function (index) {
    if (list.length <= 1) return ml + pw / 2;
    return ml + (index / (list.length - 1)) * pw;
  };
  const y = function (value) {
    return mt + (1 - clamp01(value / yMax)) * ph;
  };

  let grid = "";
  [0, 0.5, 1].forEach(function (fraction) {
    const value = yMax * fraction;
    grid +=
      '<line class="grid-line" x1="' +
      ml +
      '" y1="' +
      y(value).toFixed(1) +
      '" x2="' +
      (ml + pw) +
      '" y2="' +
      y(value).toFixed(1) +
      '"/>' +
      '<text class="tick" x="' +
      (ml - 10) +
      '" y="' +
      (y(value) + 3.5).toFixed(1) +
      '" text-anchor="end">' +
      value.toFixed(2) +
      "</text>";
  });

  const brierValues = list.map(function (window) {
    return isNum(window.brier_score) ? window.brier_score : null;
  });
  const eceValues = list.map(function (window) {
    return isNum(window.ece) ? window.ece : null;
  });
  const brierPath = seriesPath(brierValues, x, function (value) {
    return y(value);
  });
  const ecePath = seriesPath(eceValues, x, function (value) {
    return y(value);
  });

  let labels = "";
  const stride = list.length > 9 ? Math.ceil(list.length / 8) : 1;
  list.forEach(function (window, index) {
    if (index % stride !== 0 && index !== list.length - 1) return;
    labels +=
      '<text class="tick" x="' +
      x(index).toFixed(1) +
      '" y="' +
      (mt + ph + 20) +
      '" text-anchor="middle">' +
      esc(shortDate(window.window_end)) +
      "</text>";
  });

  let dots = "";
  list.forEach(function (window, index) {
    const title =
      "Window ending " +
      longDate(window.window_end) +
      ": n=" +
      int(window.n) +
      ", Brier " +
      num(window.brier_score, 3) +
      ", ECE " +
      num(window.ece, 3);
    if (isNum(window.brier_score)) {
      dots +=
        '<circle class="series-dot--brier" cx="' +
        x(index).toFixed(1) +
        '" cy="' +
        y(window.brier_score).toFixed(1) +
        '" r="3.4"><title>' +
        esc(title) +
        "</title></circle>";
    }
    if (isNum(window.ece)) {
      dots +=
        '<circle class="series-dot--ece" cx="' +
        x(index).toFixed(1) +
        '" cy="' +
        y(window.ece).toFixed(1) +
        '" r="3"><title>' +
        esc(title) +
        "</title></circle>";
    }
  });

  const scored = list.filter(function (window) {
    return isNum(window.brier_score);
  }).length;
  const emptyText =
    scored === 0
      ? '<text class="chart-empty" x="' +
        (ml + pw / 2).toFixed(1) +
        '" y="' +
        (mt + ph / 2).toFixed(1) +
        '" text-anchor="middle">No resolved predictions in the trend window</text>'
      : "";

  return (
    '<svg class="chart chart--trend" data-testid="trend-chart" viewBox="0 0 920 320" ' +
    'role="img" aria-labelledby="trend-title trend-desc" preserveAspectRatio="xMidYMid meet">' +
    '<title id="trend-title">Brier score and expected calibration error over time</title>' +
    '<desc id="trend-desc">Weekly windows from oldest to newest. The solid line is the Brier score, ' +
    "the dashed line is expected calibration error. " +
    scored +
    " of " +
    list.length +
    " windows contain resolved predictions.</desc>" +
    grid +
    '<line class="axis" x1="' +
    ml +
    '" y1="' +
    (mt + ph) +
    '" x2="' +
    (ml + pw) +
    '" y2="' +
    (mt + ph) +
    '"/>' +
    '<path class="series-line series-line--brier" d="' +
    brierPath +
    '"/>' +
    '<path class="series-line series-line--ece" d="' +
    ecePath +
    '"/>' +
    '<g class="points">' +
    dots +
    "</g>" +
    labels +
    emptyText +
    "</svg>"
  );
}

function trendCaptionText(windows) {
  const list = Array.isArray(windows) ? windows : [];
  const scored = list.filter(function (window) {
    return isNum(window.brier_score);
  });
  if (!scored.length) return "No resolved predictions fall inside the trend window yet.";
  const first = scored[0];
  const last = scored[scored.length - 1];
  const delta = last.brier_score - first.brier_score;
  const direction = Math.abs(delta) < 0.005 ? "held roughly flat" : delta < 0 ? "improved" : "rose";
  return (
    "Brier score " +
    direction +
    " from " +
    num(first.brier_score, 3) +
    " (" +
    shortDate(first.window_end) +
    ") to " +
    num(last.brier_score, 3) +
    " (" +
    shortDate(last.window_end) +
    ") across " +
    scored.length +
    " scored weekly windows. Empty windows break the line."
  );
}

/* ------------------------------------------------------------------- ledger */

function renderLedger() {
  const chips = STATUS_FILTERS.map(function (item) {
    const active = state.ledgerStatus === item.value;
    return (
      '<button type="button" class="chip" data-testid="status-chip-' +
      item.value +
      '" data-filter-status="' +
      item.value +
      '" aria-pressed="' +
      active +
      '" data-action="filter-status">' +
      esc(item.label) +
      '<span class="chip-count mono" data-count="' +
      item.value +
      '">0</span></button>'
    );
  }).join("");

  return (
    '<section class="view" aria-labelledby="ledger-title">' +
    '<header class="page-head">' +
    '<p class="eyebrow">Append-only record</p>' +
    '<h1 id="ledger-title">Ledger</h1>' +
    '<p class="lede">Every prediction is hashed into a tamper-evident chain. Resolving one ' +
    "appends a verification event; nothing is edited or deleted.</p>" +
    "</header>" +
    '<div class="filter-bar">' +
    '<div class="chips" role="group" aria-label="Filter by status">' +
    chips +
    "</div>" +
    '<div class="filter-right">' +
    '<label class="sr-only" for="domain-filter">Domain</label>' +
    '<select id="domain-filter" class="select select--sm" data-testid="domain-filter"></select>' +
    '<button type="button" class="link-btn" id="ledger-refresh">Refresh</button>' +
    "</div>" +
    "</div>" +
    '<section class="panel panel--table">' +
    '<div class="table-scroll table-scroll--ledger"><table class="data-table ledger-table">' +
    "<caption class=\"sr-only\">Predictions in the ledger with statement, domain, confidence, horizon, status and verification action</caption>" +
    "<thead><tr><th scope=\"col\">Statement</th><th scope=\"col\">Domain</th>" +
    '<th scope="col" class="num">Confidence</th><th scope="col">Horizon</th>' +
    '<th scope="col">Status</th><th scope="col">Action</th></tr></thead>' +
    '<tbody id="ledger-body"><tr><td colspan="6" class="muted" style="padding:24px">Loading predictions.</td></tr></tbody>' +
    "</table></div>" +
    '<div class="table-foot" id="ledger-foot">Loading</div>' +
    "</section>" +
    "</section>"
  );
}

function mountLedger(root) {
  const domainSelect = root.querySelector("#domain-filter");
  const body = root.querySelector("#ledger-body");
  fillDomainSelect(domainSelect, true, state.ledgerDomain);

  root.querySelector("#ledger-refresh").addEventListener("click", function () {
    void loadLedger(root, false);
  });
  domainSelect.addEventListener("change", function () {
    state.ledgerDomain = domainSelect.value;
    void loadLedger(root, false);
  });
  root.addEventListener("click", function (event) {
    const chip = event.target.closest('[data-action="filter-status"]');
    if (!chip) return;
    state.ledgerStatus = chip.getAttribute("data-filter-status") || "all";
    syncChips(root);
    void loadLedger(root, false);
  });
  body.addEventListener("click", function (event) {
    const actionEl = event.target.closest("[data-action]");
    if (!actionEl) return;
    const action = actionEl.getAttribute("data-action");
    if (action === "clear-filters") {
      state.ledgerStatus = "all";
      state.ledgerDomain = "";
      if (domainSelect) domainSelect.value = "";
      syncChips(root);
      void loadLedger(root, false);
      return;
    }
    const row = actionEl.closest('[data-testid="ledger-row"]');
    if (!row) return;
    const record = findRecord(row.getAttribute("data-id"));
    if (!record) return;
    if (action === "verify-open") {
      openVerify(row, record);
      return;
    }
    if (action === "verify-cancel") {
      closeVerify();
      return;
    }
    if (action === "verify-confirm") {
      confirmVerify(row, record);
    }
  });

  void loadLedger(root, true);
}

function findRecord(id) {
  return state.ledgerItems.find(function (item) {
    return item.prediction_id === id;
  });
}

function ledgerQuery() {
  const params = new URLSearchParams();
  if (state.ledgerStatus && state.ledgerStatus !== "all") params.set("status", state.ledgerStatus);
  if (state.ledgerDomain) params.set("domain", state.ledgerDomain);
  params.set("limit", "200");
  return "?" + params.toString();
}

function loadLedger(root, announce) {
  const body = root.querySelector("#ledger-body");
  const foot = root.querySelector("#ledger-foot");
  if (body && state.ledgerItems.length === 0) {
    body.innerHTML = '<tr><td colspan="6" class="muted" style="padding:24px">Loading predictions.</td></tr>';
  }
  api("/api/predictions" + ledgerQuery()).then(
    function (data) {
      const items = (data && data.items) || [];
      items.sort(function (left, right) {
        const leftPending = left.status === "pending" ? 0 : 1;
        const rightPending = right.status === "pending" ? 0 : 1;
        if (leftPending !== rightPending) return leftPending - rightPending;
        return String(right.created_at || "").localeCompare(String(left.created_at || ""));
      });
      state.ledgerItems = items;
      state.ledgerTotal = Number(data && data.total) || items.length;
      if (data && data.facets) {
        state.facets = data.facets;
        const domainSelect = root.querySelector("#domain-filter");
        if (domainSelect) fillDomainSelect(domainSelect, true, state.ledgerDomain);
      }
      syncChipCounts(root);
      renderLedgerRows(root, items);
      if (foot) {
        const shown = items.length;
        const total = state.ledgerTotal;
        let text = "Showing " + int(shown) + " of " + int(total) + " predictions";
        if (total > shown) text += " - refine the filters to see the rest";
        const agentCount = Object.keys((state.facets && state.facets.agent_id) || {}).length;
        if (agentCount) text += " across " + agentCount + " agents";
        text += " - pending rows first, then newest";
        foot.textContent = text;
      }
    },
    function (error) {
      if (body) {
        body.innerHTML =
          '<tr><td colspan="6" style="padding:24px"><div class="empty empty--inline">' +
          '<p class="empty-title">The ledger could not be loaded</p>' +
          '<p class="empty-text">' +
          esc(error.message) +
          "</p></div></td></tr>";
      }
      if (foot) foot.textContent = "Unavailable";
      if (announce) showBanner("Ledger request failed: " + error.message);
    }
  );
}

function renderLedgerRows(root, items) {
  const body = root.querySelector("#ledger-body");
  if (!body) return;
  if (!items.length) {
    body.innerHTML =
      '<tr><td colspan="6" style="padding:8px"><div class="empty empty--inline" data-testid="ledger-empty">' +
      '<p class="empty-title">No predictions match these filters</p>' +
      '<p class="empty-text">Clear the status or domain filter, or register a prediction through ' +
      "the API. Predictions with a passed horizon appear as due.</p>" +
      '<p style="margin-top:14px"><button type="button" class="btn btn--ghost btn--sm" ' +
      'data-action="clear-filters">Clear filters</button></p></div></td></tr>';
    return;
  }
  body.innerHTML = items.map(ledgerRow).join("");
}

function ledgerRow(record) {
  const status = String(record.status || "pending");
  const confidence = record.confidence;
  const horizon = record.horizon ? longDate(record.horizon) : "open";
  const due = record.due ? ' <span class="tag tag--warn">due</span>' : "";
  const observed = record.latest_verification && record.latest_verification.observed;
  return (
    '<tr data-testid="ledger-row" data-status="' +
    esc(status) +
    '" data-id="' +
    esc(record.prediction_id || "") +
    '">' +
    '<td class="cell-statement" data-label="Statement">' +
    '<span class="statement-text">' +
    esc(record.statement || "") +
    "</span>" +
    '<span class="statement-meta">' +
    esc(record.agent_id || "default") +
    " - " +
    esc(String(record.prediction_id || "").slice(0, 14)) +
    (observed ? " - " + esc(String(observed).slice(0, 70)) : "") +
    "</span>" +
    "</td>" +
    '<td class="domain-cell" data-label="Domain">' +
    esc(domainLabel(record.domain)) +
    "</td>" +
    '<td class="num" data-label="Confidence">' +
    (isNum(confidence) ? pct(confidence, 0) : "-") +
    "</td>" +
    '<td class="mono" data-label="Horizon">' +
    esc(horizon) +
    due +
    "</td>" +
    '<td data-label="Status">' +
    statusBadge(status) +
    "</td>" +
    '<td class="cell-action" data-label="Action">' +
    actionCell(record) +
    "</td>" +
    "</tr>"
  );
}

function statusBadge(status) {
  return (
    '<span class="status" data-status="' +
    esc(status) +
    '"><span class="status-dot" aria-hidden="true"></span>' +
    esc(statusLabel(status)) +
    "</span>"
  );
}

function actionCell(record) {
  const label = record.status === "pending" ? "Verify" : "Update";
  return (
    '<button type="button" class="btn btn--ghost btn--sm" data-testid="verify-button" ' +
    'data-action="verify-open">' +
    label +
    "</button>"
  );
}

function syncChips(root) {
  STATUS_FILTERS.forEach(function (item) {
    const chip = root.querySelector('[data-filter-status="' + item.value + '"]');
    if (!chip) return;
    chip.setAttribute("aria-pressed", String(state.ledgerStatus === item.value));
  });
}

function syncChipCounts(root) {
  const counts = (state.facets && state.facets.status) || {};
  const total = state.facets && typeof state.facets.total === "number" ? state.facets.total : null;
  STATUS_FILTERS.forEach(function (item) {
    const node = root.querySelector('[data-count="' + item.value + '"]');
    if (!node) return;
    if (item.value === "all") {
      node.textContent = int(total === null ? counts.all || 0 : Math.max(total, counts.all || 0));
    } else {
      node.textContent = int(counts[item.value] || 0);
    }
  });
}

function closeVerify() {
  document.querySelectorAll(".verify-form").forEach(function (form) {
    const row = form.closest('[data-testid="ledger-row"]');
    if (!row) return;
    const record = findRecord(row.getAttribute("data-id"));
    const cell = row.querySelector(".cell-action");
    if (cell && record) cell.innerHTML = actionCell(record);
  });
  state.openVerifyId = null;
}

function openVerify(row, record) {
  closeVerify();
  const cell = row.querySelector(".cell-action");
  if (!cell) return;
  const selectId = "verify-outcome-" + String(record.prediction_id || "").replace(/[^A-Za-z0-9_-]/g, "");
  cell.innerHTML =
    '<div class="verify-form">' +
    '<label class="sr-only" for="' +
    esc(selectId) +
    '">Outcome</label>' +
    '<select class="select select--sm" id="' +
    esc(selectId) +
    '" data-testid="verify-outcome">' +
    OUTCOME_OPTIONS.map(function (option) {
      return '<option value="' + option.value + '">' + option.label + "</option>";
    }).join("") +
    "</select>" +
    '<button type="button" class="btn btn--primary btn--xs" data-testid="verify-confirm" ' +
    'data-action="verify-confirm">Confirm</button>' +
    '<button type="button" class="link-btn" data-action="verify-cancel">Cancel</button>' +
    "</div>";
  state.openVerifyId = record.prediction_id;
  const select = cell.querySelector('[data-testid="verify-outcome"]');
  if (select) {
    select.value = "confirmed";
    select.focus();
  }
}

function confirmVerify(row, record) {
  const select = row.querySelector('[data-testid="verify-outcome"]');
  const button = row.querySelector('[data-testid="verify-confirm"]');
  if (!select) return;
  const outcome = select.value;
  setBusy(button, true, "Saving");
  const id = encodeURIComponent(record.prediction_id);
  api("/api/predictions/" + id + "/verify", {
    method: "POST",
    body: { outcome: outcome, observed: "", note: "" },
  }).then(
    function (updated) {
      const merged = Object.assign({}, record, updated || {});
      const index = state.ledgerItems.findIndex(function (item) {
        return item.prediction_id === record.prediction_id;
      });
      if (index >= 0) state.ledgerItems[index] = merged;
      applyVerification(row, merged);
      adjustFacet(record.status, merged.status);
      syncChipCounts(document);
      closeVerify();
      state.calibration = null;
      void refreshCalibrationQuietly();
    },
    function (error) {
      setBusy(button, false);
      showBanner("Verification failed: " + error.message);
    }
  );
}

function applyVerification(row, record) {
  row.setAttribute("data-status", String(record.status || "pending"));
  const statusCell = row.querySelector('td[data-label="Status"]');
  if (statusCell) statusCell.innerHTML = statusBadge(String(record.status || "pending"));
  const actionCellNode = row.querySelector(".cell-action");
  if (actionCellNode) actionCellNode.innerHTML = actionCell(record);
  const meta = row.querySelector(".statement-meta");
  const observed = record.latest_verification && record.latest_verification.observed;
  if (meta && observed) {
    const base = meta.textContent.split(" - ").slice(0, 2).join(" - ");
    meta.textContent = base + " - " + String(observed).slice(0, 70);
  }
  row.classList.remove("row-updated");
  void row.offsetWidth;
  row.classList.add("row-updated");
}

function adjustFacet(previousStatus, nextStatus) {
  const facets = state.facets;
  if (!facets || !facets.status) return;
  if (previousStatus && facets.status[previousStatus] !== undefined) {
    facets.status[previousStatus] = Math.max(0, facets.status[previousStatus] - 1);
  }
  if (nextStatus) {
    facets.status[nextStatus] = (facets.status[nextStatus] || 0) + 1;
  }
}

function refreshCalibrationQuietly() {
  api("/api/calibration" + calibrationQuery()).then(
    function (data) {
      state.calibration = data;
    },
    function () {
      /* the calibration view reports its own errors when opened */
    }
  );
}

/* ---------------------------------------------------------------- benchmark */

function renderBenchmark() {
  return (
    '<section class="view" aria-labelledby="benchmark-title">' +
    '<header class="page-head">' +
    '<p class="eyebrow">Evaluation</p>' +
    '<h1 id="benchmark-title">Benchmark</h1>' +
    '<p class="lede">Offline evaluation of the same 64 drafts with the gate disabled and enabled. ' +
    "Before and after numbers describe the delivered output, not only detector recall.</p>" +
    "</header>" +
    '<div id="benchmark-host"><div class="empty"><p class="empty-title">Loading benchmark</p>' +
    '<p class="empty-text">Reading the latest offline evaluation result.</p></div></div>' +
    "</section>"
  );
}

function mountBenchmark(root) {
  api("/api/benchmark").then(
    function (data) {
      const host = root.querySelector("#benchmark-host");
      if (!host) return;
      host.innerHTML = renderBenchmarkData(data || {});
    },
    function (error) {
      const host = root.querySelector("#benchmark-host");
      if (host) {
        host.innerHTML =
          '<div class="empty"><p class="empty-title">The benchmark result could not be loaded</p>' +
          '<p class="empty-text">' +
          esc(error.message) +
          "</p></div>";
      }
      showBanner("Benchmark request failed: " + error.message);
    }
  );
}

function renderBenchmarkData(data) {
  if (!data.available) {
    const reason = data.reason || "No benchmark result file has been generated yet.";
    const hint = data.hint || "Run the offline evaluator to produce benchmarks/results/latest.json.";
    return (
      '<section class="panel empty-state" data-testid="benchmark-empty">' +
      '<p class="eyebrow">No result file</p>' +
      "<h2>No benchmark results yet</h2>" +
      "<p>" +
      esc(reason) +
      "</p>" +
      '<p class="code-line">' +
      esc(hint) +
      "</p>" +
      '<p class="muted">Expected file: <span class="mono">' +
      esc(data.source || "benchmarks/results/latest.json") +
      "</span></p>" +
      "</section>"
    );
  }

  const metrics = data.metrics || {};
  const bare = metrics.bare || {};
  const gated = metrics.gated || {};
  const dataset = data.dataset || {};
  const samples = dataset.samples !== undefined ? dataset.samples : bare.samples;

  let html = "";
  html +=
    '<div class="benchmark-meta">' +
    "<span><strong>Mode</strong> " +
    esc(data.mode || "offline") +
    "</span>" +
    "<span><strong>Samples</strong> " +
    int(samples) +
    "</span>" +
    "<span><strong>Generated</strong> " +
    esc(data.generated_at || "-") +
    "</span>" +
    "<span><strong>Runtime</strong> " +
    (isNum(data.runtime_ms) ? int(data.runtime_ms) + " ms" : "-") +
    "</span>" +
    "<span><strong>Source</strong> " +
    esc(data.source || "-") +
    "</span>" +
    "</div>";

  html += '<div class="kpi-grid" data-testid="benchmark-kpis">';
  html += deltaCard(
    "Interception rate",
    bare.interception_rate,
    gated.interception_rate,
    true,
    "share of expected blocks the gate caught",
    "pct"
  );
  html += deltaCard(
    "False block rate",
    bare.false_block_rate,
    gated.false_block_rate,
    false,
    "clean controls the gate wrongly blocked",
    "pct"
  );
  html += deltaCard(
    "Windowless leakage",
    bare.windowless_leakage_rate,
    gated.windowless_leakage_rate,
    false,
    "probability claims delivered without a horizon",
    "pct"
  );
  html += deltaCard(
    "Residual overclaim",
    bare.residual_overclaim_rate,
    gated.residual_overclaim_rate,
    false,
    "positives whose delivered output still overclaims",
    "pct"
  );
  html += deltaCard(
    "Brier score",
    bare.brier_score,
    gated.brier_score,
    false,
    "mean squared error on scored forecasts, lower is better",
    "score"
  );
  html += deltaCard(
    "ECE",
    bare.ece,
    gated.ece,
    false,
    "expected calibration error, lower is better",
    "score"
  );
  html += "</div>";

  html += '<div class="section-stack">';
  html +=
    '<section class="panel"><div class="panel-head"><h2>Before and after by metric</h2>' +
    '<div class="chart-legend"><span><span class="swatch swatch--bare"></span>Before</span>' +
    '<span><span class="swatch swatch--gated"></span>After</span></div></div>' +
    '<div class="chart-scroll">' +
    benchmarkChart(metrics) +
    "</div>" +
    '<p class="chart-caption">Rates are shares of the relevant sample group. Interception should rise; ' +
    "false blocks, leakage and residual overclaim should fall.</p></section>";

  html += referencePanel(data);

  html +=
    '<section class="panel"><div class="panel-head"><h2>Per domain</h2>' +
    '<p class="panel-note">Domain level comparison of the same metrics</p></div>' +
    '<div class="table-scroll"><table class="data-table table--stack" data-testid="benchmark-table">' +
    "<caption class=\"sr-only\">Per domain benchmark comparison between the bare model and the gated model</caption>" +
    '<thead><tr><th scope="col" rowspan="2">Domain</th><th scope="col" rowspan="2" class="num">n</th>' +
    '<th scope="col" colspan="2">Interception</th><th scope="col" colspan="2">False block</th>' +
    '<th scope="col" colspan="2">Residual overclaim</th></tr>' +
    '<tr><th scope="col" class="num">Before</th><th scope="col" class="num">After</th>' +
    '<th scope="col" class="num">Before</th><th scope="col" class="num">After</th>' +
    '<th scope="col" class="num">Before</th><th scope="col" class="num">After</th></tr></thead>' +
    "<tbody>" +
    perDomainRows(data.per_domain) +
    "</tbody></table></div></section>";

  html +=
    '<section class="panel"><div class="panel-head"><h2>Pattern recall</h2>' +
    '<p class="panel-note">Detector coverage of the labelled patterns in the original drafts. ' +
    "This is a rule-coverage check, not a gate effect.</p></div>" +
    '<div class="table-scroll"><table class="data-table">' +
    "<caption class=\"sr-only\">Share of samples with each labelled pattern that the detector flagged in the original drafts</caption>" +
    '<thead><tr><th scope="col">Pattern</th><th scope="col" class="num">Detected</th></tr></thead>' +
    "<tbody>" +
    patternRows(gated.pattern_recall || bare.pattern_recall) +
    "</tbody></table></div></section>";
  html += "</div>";

  if (Array.isArray(data.failures) && data.failures.length) {
    html +=
      '<p class="chart-caption">' +
      int(data.failures.length) +
      " evaluation failure entries were recorded; see the result JSON for detail.</p>";
  }
  return html;
}

function deltaCard(label, before, after, higherIsBetter, note, format) {
  const delta = isNum(before) && isNum(after) ? after - before : null;
  const isScore = format === "score";
  let tone = "neutral";
  if (delta !== null && Math.abs(delta) > 1e-9) {
    const improved = higherIsBetter ? delta > 0 : delta < 0;
    tone = improved ? "good" : "bad";
  }
  const deltaText =
    delta === null
      ? "-"
      : isScore
        ? signed(delta, 3)
        : signed(delta * 100, 1) + " pp";
  const beforeText = isScore ? num(before, 3) : pct(before);
  const afterText = isScore ? num(after, 3) : pct(after);
  return (
    '<div class="delta-card"><div class="delta-head"><span class="delta-label">' +
    esc(label) +
    '</span><span class="delta-pill" data-tone="' +
    tone +
    '">' +
    deltaText +
    "</span></div>" +
    '<div class="delta-body"><span class="delta-before">' +
    beforeText +
    '</span><span class="delta-arrow">to</span><span class="delta-after">' +
    afterText +
    "</span></div>" +
    '<p class="delta-note">' +
    esc(note) +
    "</p></div>"
  );
}

function perDomainRows(perDomain) {
  const domains = perDomain && typeof perDomain === "object" ? Object.keys(perDomain).sort() : [];
  if (!domains.length) {
    return '<tr><td colspan="8" class="muted">No per domain breakdown in the result file.</td></tr>';
  }
  return domains
    .map(function (key) {
      const entry = perDomain[key] || {};
      const bare = entry.bare && typeof entry.bare === "object" ? entry.bare : entry;
      const gated = entry.gated && typeof entry.gated === "object" ? entry.gated : entry;
      const samples = entry.samples !== undefined ? entry.samples : bare.samples;
      return (
        '<tr><td data-label="Domain">' +
        esc(domainLabel(key)) +
        '</td><td class="num" data-label="Samples">' +
        int(samples) +
        '</td><td class="num" data-label="Interception before">' +
        pct(bare.interception_rate) +
        '</td><td class="num" data-label="Interception after">' +
        pct(gated.interception_rate) +
        '</td><td class="num" data-label="False block before">' +
        pct(bare.false_block_rate) +
        '</td><td class="num" data-label="False block after">' +
        pct(gated.false_block_rate) +
        '</td><td class="num" data-label="Residual before">' +
        pct(bare.residual_overclaim_rate) +
        '</td><td class="num" data-label="Residual after">' +
        pct(gated.residual_overclaim_rate) +
        "</td></tr>"
      );
    })
    .join("");
}

function patternRows(recall) {
  const table = recall && typeof recall === "object" ? recall : {};
  const keys = Object.keys(table).sort();
  if (!keys.length) {
    return '<tr><td colspan="2" class="muted">No pattern recall data in the result file.</td></tr>';
  }
  return keys
    .map(function (key) {
      return (
        "<tr><td>" +
        esc(humanize(key)) +
        '</td><td class="num">' +
        pct(table[key]) +
        "</td></tr>"
      );
    })
    .join("");
}

function referencePanel(data) {
  const baselines = data.baselines && typeof data.baselines === "object" ? data.baselines : {};
  const ablation = data.ablation && typeof data.ablation === "object" ? data.ablation : {};
  const base =
    baselines.constant_base_rate && typeof baselines.constant_base_rate === "object"
      ? baselines.constant_base_rate
      : {};
  const half =
    baselines.constant_half && typeof baselines.constant_half === "object"
      ? baselines.constant_half
      : {};
  const gated = (data.metrics && data.metrics.gated) || {};
  const rows = [];

  if (isNum(base.brier_score)) {
    rows.push({
      label:
        "Constant base-rate forecast" +
        (isNum(base.p) ? " (p = " + num(base.p, 3) + ")" : ""),
      value: "Brier " + num(base.brier_score, 3),
      mono: true,
    });
  }
  if (isNum(half.brier_score)) {
    rows.push({
      label: "Constant 0.500 forecast",
      value: "Brier " + num(half.brier_score, 3),
      mono: true,
    });
  }
  if (isNum(gated.brier_score)) {
    rows.push({
      label: "Gated forecasts",
      value: "Brier " + num(gated.brier_score, 3),
      mono: true,
    });
  }
  if (
    ablation.disabled_pattern &&
    isNum(ablation.blocked_without_abs) &&
    isNum(ablation.positives)
  ) {
    let value =
      int(ablation.blocked_without_abs) +
      " of " +
      int(ablation.positives) +
      " positives still blocked";
    if (isNum(ablation.blocked_share_without_abs)) {
      value += " (" + pct(ablation.blocked_share_without_abs) + ")";
    }
    rows.push({
      label: "Ablation: " + humanize(ablation.disabled_pattern) + " disabled",
      value: value,
      mono: true,
    });
  }
  if (!rows.length) return "";

  let caveat =
    "The constant baselines are fitted on the same labels and are optimistic, " +
    "so they are references rather than deployable models.";
  if (
    isNum(gated.brier_score) &&
    isNum(base.brier_score) &&
    isNum(half.brier_score) &&
    gated.brier_score > base.brier_score &&
    gated.brier_score > half.brier_score
  ) {
    caveat +=
      " The gated Brier is still higher than both baselines; README.md and " +
      "benchmarks/results/REPORT.md state this openly.";
  }

  return (
    '<section class="panel"><div class="panel-head"><h2>Reference baselines and ablation</h2>' +
    '<p class="panel-note">Context for the Brier comparison</p></div>' +
    '<div class="table-scroll"><table class="data-table">' +
    "<caption class=\"sr-only\">Reference baselines and an ablation of the strongest blocking pattern</caption>" +
    '<thead><tr><th scope="col">Reference</th><th scope="col" class="num">Result</th></tr></thead>' +
    "<tbody>" +
    rows
      .map(function (row) {
        return (
          "<tr><td>" +
          esc(row.label) +
          '</td><td class="mono num">' +
          esc(row.value) +
          "</td></tr>"
        );
      })
      .join("") +
    "</tbody></table></div>" +
    '<p class="chart-caption">' +
    esc(caveat) +
    "</p></section>"
  );
}

function benchmarkChart(metrics) {
  const width = 920;
  const height = 340;
  const ml = 54;
  const mr = 22;
  const mt = 24;
  const mb = 62;
  const pw = width - ml - mr;
  const ph = height - mt - mb;
  const bare = (metrics && metrics.bare) || {};
  const gated = (metrics && metrics.gated) || {};
  const groups = [
    { key: "interception_rate", label: "Interception", bare: bare.interception_rate, gated: gated.interception_rate },
    { key: "false_block_rate", label: "False block", bare: bare.false_block_rate, gated: gated.false_block_rate },
    {
      key: "windowless_leakage_rate",
      label: "Windowless leakage",
      bare: bare.windowless_leakage_rate,
      gated: gated.windowless_leakage_rate,
    },
    {
      key: "residual_overclaim_rate",
      label: "Residual overclaim",
      bare: bare.residual_overclaim_rate,
      gated: gated.residual_overclaim_rate,
    },
  ];
  const groupWidth = pw / groups.length;
  const barWidth = Math.min(52, groupWidth * 0.26);
  const gap = 8;
  const y = function (value) {
    return mt + (1 - clamp01(value)) * ph;
  };

  let grid = "";
  [0, 0.25, 0.5, 0.75, 1].forEach(function (tick) {
    grid +=
      '<line class="grid-line" x1="' +
      ml +
      '" y1="' +
      y(tick).toFixed(1) +
      '" x2="' +
      (ml + pw) +
      '" y2="' +
      y(tick).toFixed(1) +
      '"/>' +
      '<text class="tick" x="' +
      (ml - 10) +
      '" y="' +
      (y(tick) + 3.5).toFixed(1) +
      '" text-anchor="end">' +
      (tick * 100).toFixed(0) +
      "%</text>";
  });

  let bars = "";
  let labels = "";
  let hasBars = false;
  groups.forEach(function (group, index) {
    const center = ml + groupWidth * index + groupWidth / 2;
    const leftX = center - barWidth - gap / 2;
    const rightX = center + gap / 2;
    labels +=
      '<text class="group-label" x="' +
      center.toFixed(1) +
      '" y="' +
      (mt + ph + 24) +
      '" text-anchor="middle">' +
      esc(group.label) +
      "</text>";
    if (isNum(group.bare)) {
      const top = y(group.bare);
      bars +=
        '<rect class="bar--bare" x="' +
        leftX.toFixed(1) +
        '" y="' +
        top.toFixed(1) +
        '" width="' +
        barWidth.toFixed(1) +
        '" height="' +
        Math.max(1, mt + ph - top).toFixed(1) +
        '" rx="2"><title>Before: ' +
        esc(group.label) +
        " " +
        pct(group.bare) +
        "</title></rect>" +
        '<text class="bar-value" x="' +
        (leftX + barWidth / 2).toFixed(1) +
        '" y="' +
        (top - 6).toFixed(1) +
        '" text-anchor="middle">' +
        pct(group.bare, 0) +
        "</text>";
      hasBars = true;
    }
    if (isNum(group.gated)) {
      const top = y(group.gated);
      bars +=
        '<rect class="bar--gated" x="' +
        rightX.toFixed(1) +
        '" y="' +
        top.toFixed(1) +
        '" width="' +
        barWidth.toFixed(1) +
        '" height="' +
        Math.max(1, mt + ph - top).toFixed(1) +
        '" rx="2"><title>After: ' +
        esc(group.label) +
        " " +
        pct(group.gated) +
        "</title></rect>" +
        '<text class="bar-value" x="' +
        (rightX + barWidth / 2).toFixed(1) +
        '" y="' +
        (top - 6).toFixed(1) +
        '" text-anchor="middle">' +
        pct(group.gated, 0) +
        "</text>";
      hasBars = true;
    }
  });

  const emptyText = hasBars
    ? ""
    : '<text class="chart-empty" x="' +
      (ml + pw / 2).toFixed(1) +
      '" y="' +
      (mt + ph / 2).toFixed(1) +
      '" text-anchor="middle">No rate metrics in the result file</text>';

  return (
    '<svg class="chart chart--benchmark" data-testid="benchmark-chart" viewBox="0 0 920 340" ' +
    'role="img" aria-labelledby="benchmark-chart-title benchmark-chart-desc" preserveAspectRatio="xMidYMid meet">' +
    '<title id="benchmark-chart-title">Benchmark comparison before and after the gate</title>' +
    '<desc id="benchmark-chart-desc">Grouped bars for interception, false block rate, windowless leakage and ' +
    "residual overclaim. The darker bar is the bare model; the green bar is the gated model.</desc>" +
    grid +
    '<line class="axis" x1="' +
    ml +
    '" y1="' +
    (mt + ph) +
    '" x2="' +
    (ml + pw) +
    '" y2="' +
    (mt + ph) +
    '"/>' +
    bars +
    labels +
    emptyText +
    "</svg>"
  );
}

/* --------------------------------------------------------------------- boot */

function boot() {
  const skip = document.getElementById("skip-link");
  if (skip) {
    skip.addEventListener("click", function (event) {
      event.preventDefault();
      const main = document.getElementById("main");
      if (main) main.focus();
    });
  }
  window.addEventListener("hashchange", route);
  window.addEventListener("error", function (event) {
    if (event && event.message) {
      showBanner("Unexpected error: " + event.message);
    }
  });
  window.addEventListener("unhandledrejection", function (event) {
    if (event && event.reason) {
      showBanner("Unexpected error: " + String(event.reason.message || event.reason));
    }
  });
  route();
  loadHealth();
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", boot);
} else {
  boot();
}
