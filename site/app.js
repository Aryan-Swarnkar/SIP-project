/* Page assembly and static tables. Chart and interaction code loads after this file. */
(() => {
  "use strict";

  const DATA = window.DATA;
  if (!DATA) return;

  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));

  const esc = (value) =>
    String(value).replace(/[&<>"']/g, (char) => ({
      "&": "&amp;",
      "<": "&lt;",
      ">": "&gt;",
      '"': "&quot;",
      "'": "&#39;",
    }[char]));

  const fmt = (value, digits = 3) => {
    if (value === null || value === undefined || Number.isNaN(Number(value))) return "—";
    return Number(value).toFixed(digits);
  };
  const pct = (value, digits = 1) => {
    if (value === null || value === undefined || Number.isNaN(Number(value))) return "—";
    return `${(Number(value) * 100).toFixed(digits)}%`;
  };
  const signed = (value, digits = 3) => {
    if (value === null || value === undefined || Number.isNaN(Number(value))) return "—";
    const number = Number(value);
    if (Math.abs(number) < 0.5 * Math.pow(10, -digits)) return (0).toFixed(digits);
    return `${number > 0 ? "+" : "−"}${Math.abs(number).toFixed(digits)}`;
  };
  const signedPoints = (value) => {
    if (value === null || value === undefined || Number.isNaN(Number(value))) return "—";
    const number = Number(value) * 100;
    if (Math.abs(number) < 0.05) return "0.0 pts";
    return `${number > 0 ? "+" : "−"}${Math.abs(number).toFixed(1)} pts`;
  };
  const int = (value) =>
    value === null || value === undefined ? "—" : Number(value).toLocaleString("en-US");

  const numberWords = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
  ];
  const word = (value) => {
    const number = Number(value);
    const base = numberWords[number] || String(value);
    return base.charAt(0).toUpperCase() + base.slice(1);
  };

  const formatters = {
    int,
    word,
    wordlower: (value) => word(value).toLowerCase(),
    num1: (value) => fmt(value, 1),
    num2: (value) => fmt(value, 2),
    num3: (value) => fmt(value, 3),
    pct0: (value) => pct(value, 0),
    pct1: (value) => pct(value, 1),
    signed3: (value) => signed(value, 3),
    signedPct1: (value) => signed(value, 3),
  };

  function getPath(object, path) {
    return path.split(".").reduce((current, key) => (current == null ? undefined : current[key]), object);
  }

  function bindValues() {
    $$("[data-bind]").forEach((element) => {
      const value = getPath(DATA, element.dataset.bind);
      const formatter = formatters[element.dataset.fmt] || String;
      element.textContent = value === null || value === undefined ? "—" : formatter(value);
    });
  }

  function applyAvailability() {
    $$("[data-requires]").forEach((element) => {
      const keys = element.dataset.requires.split(",").map((key) => key.trim()).filter(Boolean);
      if (keys.some((key) => !DATA.availability[key])) element.hidden = true;
    });
    $$(".nav-desktop a, .nav-mobile a").forEach((link) => {
      const href = link.getAttribute("href");
      if (!href || !href.startsWith("#")) return;
      const section = document.querySelector(href);
      if (section && section.hidden) link.hidden = true;
      link.addEventListener("click", () => {
        const menu = link.closest("details.nav-mobile");
        if (menu) menu.open = false;
      });
    });
  }

  function setText(id, value) {
    const element = document.getElementById(id);
    if (element) element.textContent = value;
  }

  function setHtml(id, value) {
    const element = document.getElementById(id);
    if (element) element.innerHTML = value;
  }

  function cell(html, label = "", numeric = false, classes = "") {
    return { html, label, numeric, classes };
  }

  function tableHtml({ caption, head, rows, className = "stack-table" }) {
    const header = head
      .map((item) => {
        if (typeof item === "string") return `<th scope="col">${esc(item)}</th>`;
        return `<th scope="col" class="${item.numeric ? "num" : ""}">${item.html || esc(item.label)}</th>`;
      })
      .join("");
    const body = rows
      .map((row) => {
        const cells = row.cells
          .map((item) => {
            if (typeof item === "string") return `<td>${esc(item)}</td>`;
            return `<td data-label="${esc(item.label || "")}" class="${[
              item.numeric ? "num" : "",
              item.classes || "",
            ]
              .filter(Boolean)
              .join(" ")}"><div class="cell-body">${item.html}</div></td>`;
          })
          .join("");
        return `<tr class="${row.className || ""}">${cells}</tr>`;
      })
      .join("");
    return `<table class="${className}"><caption class="sr-only">${esc(caption)}</caption><thead><tr>${header}</tr></thead><tbody>${body}</tbody></table>`;
  }

  function valueCell(value, digits = 3) {
    return `<span class="cell-value">${fmt(value, digits)}</span>`;
  }

  function ciCell(value, low, high, digits = 3) {
    if (value === null || value === undefined) return "—";
    return `<span class="cell-value">${fmt(value, digits)}</span><span class="cell-ci">${fmt(low, digits)}–${fmt(high, digits)}</span>`;
  }

  function pctCiCell(value, low, high, digits = 1) {
    if (value === null || value === undefined) return "—";
    return `<span class="cell-value">${pct(value, digits)}</span><span class="cell-ci">${pct(low, digits)}–${pct(high, digits)}</span>`;
  }

  function markerShape(shape, cls, width = 20, height = 12, x = 10, y = 6, radius = 4) {
    if (shape === "square") {
      return `<rect x="${x - radius}" y="${y - radius}" width="${radius * 2}" height="${radius * 2}" class="${cls}"/>`;
    }
    if (shape === "diamond") {
      return `<polygon points="${x},${y - radius - 1} ${x + radius + 1},${y} ${x},${y + radius + 1} ${x - radius - 1},${y}" class="${cls}"/>`;
    }
    return `<circle cx="${x}" cy="${y}" r="${radius}" class="${cls}"/>`;
  }

  function markerKey(items) {
    return items
      .map(
        (item) =>
          `<span class="${item.classes || ""}"><svg viewBox="0 0 20 12" width="26" height="12" aria-hidden="true">${markerShape(item.shape, item.cls)}</svg>${esc(item.label)}</span>`
      )
      .join("");
  }

  function mountChart(id, draw) {
    const host = document.getElementById(id);
    if (!host) return null;
    let last = -1;
    const run = (force = false) => {
      const width = Math.round(host.getBoundingClientRect().width);
      if (!width || (!force && Math.abs(width - last) < 2)) return;
      last = width;
      host.innerHTML = draw(width);
    };
    const observer = new ResizeObserver(() => run());
    observer.observe(host);
    run();
    return { redraw: () => run(true) };
  }

  // Static tables -----------------------------------------------------------

  function renderBaseline() {
    if (!DATA.baseline.available) return;
    const models = DATA.baseline.models;
    const rows = DATA.baseline.metrics.map((metric) => {
      const cells = [cell(`<strong>${esc(metric.label)}</strong>`, "")];
      models.forEach((model) => {
        const row = DATA.baseline.rows.find(
          (item) => item.model === model.id && item.metric === metric.id
        );
        cells.push(
          cell(row ? ciCell(row.value, row.ci_low, row.ci_high) : "—", model.short, true)
        );
      });
      return { cells };
    });
    setHtml(
      "baseline-table",
      tableHtml({
        caption: "Set D baseline metrics with 95 percent confidence intervals",
        head: [{ label: "Metric" }, ...models.map((model) => ({ label: model.short, numeric: true }))],
        rows,
      })
    );
  }

  function renderAblationTable() {
    if (!DATA.ablation.available) return;
    const featureLabels = Object.fromEntries(
      DATA.ablation.featureSets.map((set) => [set.id, set.label])
    );
    const modelLabels = Object.fromEntries(
      DATA.ablation.models.map((model) => [model.id, model.short])
    );
    // The feature count is constant within a set; read it from the set metadata.
    const counts = Object.fromEntries(
      DATA.ablation.featureSets.map((set) => [set.id, set.nFeatures])
    );
    const rows = DATA.ablation.rows.map((row) => ({
      cells: [
        cell(esc(featureLabels[row.feature_set] || row.feature_set), ""),
        cell(esc(modelLabels[row.model] || row.model), "Model"),
        cell(String(counts[row.feature_set] || ""), "Features", true),
        cell(ciCell(row.value, row.ci_low, row.ci_high), "AUC (95% CI)", true),
      ],
    }));
    setHtml(
      "ablation-table",
      tableHtml({
        caption: "Domain ablation ROC-AUC values with 95 percent confidence intervals",
        head: ["Feature set", "Model", { label: "Features", numeric: true }, { label: "AUC (95% CI)", numeric: true }],
        rows,
      })
    );
  }

  function renderSharedTable() {
    if (!DATA.shared.available) return;
    const siteIds = DATA.shared.sites.map((site) => site.id);
    const siteLabels = Object.fromEntries(DATA.shared.sites.map((site) => [site.id, site.label]));
    const rows = DATA.shared.features.map((feature) => {
      const zas = DATA.shared.rows.find((row) => row.feature === feature.id && row.site === "zas");
      const direction = zas ? `ZAS: ${zas.direction.replace("->", "→")}` : "";
      const cells = [
        cell(
          `<strong>${esc(feature.label)}</strong><span class="cell-note">${esc(direction)}</span>`,
          ""
        ),
      ];
      siteIds.forEach((site) => {
        const row = DATA.shared.rows.find(
          (item) => item.feature === feature.id && item.site === site
        );
        cells.push(
          cell(
            row
              ? `${valueCell(row.auc)}${row.reliable ? "" : '<span class="cell-note red">unreliable</span>'}`
              : "—",
            siteLabels[site],
            true
          )
        );
      });
      return { cells, className: feature.id === "typical_cp" ? "row-accent" : "" };
    });
    setHtml(
      "shared-table",
      tableHtml({
        caption: "AUC of the five shared features in each cohort",
        head: [{ label: "Shared feature" }, ...DATA.shared.sites.map((site) => ({ label: site.label, numeric: true }))],
        rows,
      })
    );
  }

  function renderExternalTable() {
    if (!DATA.external.available) return;
    const rows = DATA.external.sites.map((site) => ({
      cells: [
        cell(`<strong>${esc(site.label)}</strong>${site.reliable ? "" : `<span class="cell-note red">${int(site.nNormals)} normal</span>`}`, ""),
        cell(int(site.n), "Patients", true),
        cell(`${int(site.nEvents)} / ${int(site.nNormals)}`, "CAD / normal", true),
        cell(ciCell(site.auc, site.aucLow, site.aucHigh), "AUC (95% CI)", true),
        cell(pct(site.observedRate), "Observed CAD", true),
        cell(pct(site.meanPredicted), "Mean predicted", true),
      ],
    }));
    if (DATA.external.pooled) {
      const pooled = DATA.external.pooled;
      rows.push({
        cells: [
          cell(`<strong>${esc(pooled.label)}</strong>`, ""),
          cell(int(pooled.n), "Patients", true),
          cell("—", "CAD / normal", true),
          cell(ciCell(pooled.auc, pooled.aucLow, pooled.aucHigh), "AUC (95% CI)", true),
          cell(pct(pooled.observedRate), "Observed CAD", true),
          cell(pct(pooled.meanPredicted), "Mean predicted", true),
        ],
      });
    }
    setHtml(
      "external-table",
      tableHtml({
        caption: "Cross-hospital AUC, observed prevalence and mean predicted probability",
        head: ["Site", { label: "Patients", numeric: true }, { label: "CAD / normal", numeric: true }, { label: "AUC (95% CI)", numeric: true }, { label: "Observed CAD", numeric: true }, { label: "Mean predicted", numeric: true }],
        rows,
      })
    );
  }

  function renderChestPainTable() {
    if (!DATA.shared.available) return;
    const rows = DATA.shared.chestPain.map((row) => ({
      cells: [
        cell(`<strong>${esc(row.siteLabel)}</strong>${row.reliable ? "" : `<span class="cell-note red">${int(row.nHigh)} with typical CP</span>`}`, ""),
        cell(String(row.nHigh), "With CP, n", true),
        cell(pct(row.rateHigh), "CAD with CP", true),
        cell(String(row.nLow), "Without CP, n", true),
        cell(pct(row.rateLow), "CAD without CP", true),
        cell(signedPoints(row.rateDifference), "Difference", true),
        cell(fmt(row.auc), "AUC", true),
      ],
    }));
    setHtml(
      "chestpain-table",
      tableHtml({
        caption: "Typical chest pain direction by site",
        head: ["Site", { label: "With CP, n", numeric: true }, { label: "CAD with CP", numeric: true }, { label: "Without CP, n", numeric: true }, { label: "CAD without CP", numeric: true }, { label: "Difference", numeric: true }, { label: "AUC", numeric: true }],
        rows,
      })
    );
  }

  function renderCalibrationTable() {
    if (!DATA.recalibration.available) return;
    const rows = DATA.recalibration.sites.map((row) => ({
      cells: [
        cell(`<strong>${esc(row.label)}</strong>${row.reliable ? "" : '<span class="cell-note red">not usable</span>'}`, ""),
        cell(pct(row.observed), "Observed", true),
        cell(pctCiCell(row.before, row.beforeLow, row.beforeHigh), "Before", true),
        cell(pctCiCell(row.after, row.afterLow, row.afterHigh), "After", true),
        cell(ciCell(row.brierBefore, row.brierBeforeLow, row.brierBeforeHigh, 3), "Brier before", true),
        cell(ciCell(row.brierAfter, row.brierAfterLow, row.brierAfterHigh, 3), "Brier after", true),
      ],
    }));
    setHtml(
      "calibration-table",
      tableHtml({
        caption: "Predicted and observed CAD share before and after recalibration",
        head: ["Site", { label: "Observed", numeric: true }, { label: "Before", numeric: true }, { label: "After", numeric: true }, { label: "Brier before", numeric: true }, { label: "Brier after", numeric: true }],
        rows,
      })
    );
  }

  function renderPrevalenceTable() {
    if (!DATA.cohorts.available) return;
    const cohorts = [
      { label: "ZAS", n: DATA.cohorts.zas.n, events: DATA.cohorts.zas.nEvents, normals: DATA.cohorts.zas.nNormals, rate: DATA.cohorts.zas.rate },
      ...DATA.cohorts.hd.sites.map((site) => ({ label: site.label, n: site.n, events: site.nEvents, normals: site.nNormals, rate: site.rate })),
    ];
    const rows = cohorts.map((cohort) => ({
      cells: [
        cell(`<strong>${esc(cohort.label)}</strong>`, ""),
        cell(int(cohort.n), "Patients", true),
        cell(int(cohort.events), "CAD", true),
        cell(int(cohort.normals), "Normal", true),
        cell(pct(cohort.rate), "CAD share", true),
      ],
    }));
    setHtml(
      "prevalence-table",
      tableHtml({
        caption: "Cohort counts and CAD prevalence",
        head: ["Cohort", { label: "Patients", numeric: true }, { label: "CAD", numeric: true }, { label: "Normal", numeric: true }, { label: "CAD share", numeric: true }],
        rows,
      })
    );
  }

  function renderTierTable() {
    if (!DATA.tiers.available) return;
    const rows = DATA.tiers.rows.map((tier) => ({
      cells: [
        cell(`<strong>${esc(tier.label)}</strong>`, ""),
        cell(tier.cutoff, "Probability", true),
        cell(int(tier.n), "Patients", true),
        cell(pct(tier.rate), "Observed CAD", true),
      ],
    }));
    setHtml(
      "tier-table",
      tableHtml({
        caption: "Calibrated probability tiers",
        head: ["Tier", { label: "Probability", numeric: true }, { label: "Patients", numeric: true }, { label: "Observed CAD", numeric: true }],
        rows,
      })
    );
  }

  function renderConformalTable() {
    if (!DATA.conformal.available) return;
    const order = [DATA.conformal.overall, ...DATA.conformal.ageBands, ...DATA.conformal.sex];
    const label = (row) => {
      if (row.subgroup === "all") return "All";
      if (row.subgroup === "<50") return "Age under 50";
      if (row.subgroup === ">60") return "Age over 60";
      if (row.subgroup === "50-60") return "Age 50–60";
      return row.subgroup;
    };
    const rows = order.map((row) => ({
      cells: [
        cell(`<strong>${esc(label(row))}</strong>`, ""),
        cell(int(row.nPredictions), "Predictions", true),
        cell(pctCiCell(row.coverage, row.coverageLow, row.coverageHigh), "Coverage", true),
        cell(pctCiCell(row.uncertain, row.uncertainLow, row.uncertainHigh), "Both labels", true),
        cell(pctCiCell(row.accuracyNotFlagged, row.accuracyNotFlaggedLow, row.accuracyNotFlaggedHigh), "Accuracy, unambiguous", true),
        cell(pct(row.accuracyAll), "Accuracy, all", true),
      ],
    }));
    setHtml(
      "conformal-table",
      tableHtml({
        caption: "Conformal coverage and accuracy overall and by subgroup",
        head: ["Subgroup", { label: "Predictions", numeric: true }, { label: "Coverage", numeric: true }, { label: "Both labels", numeric: true }, { label: "Accuracy, unambiguous", numeric: true }, { label: "Accuracy, all", numeric: true }],
        rows,
      })
    );
  }

  function renderVersions() {
    if (!DATA.repro.available) return;
    const rows = DATA.repro.packages.map((item) => ({
      cells: [cell(esc(item.name), ""), cell(esc(item.version), "Version", true)],
    }));
    setHtml(
      "versions-table",
      tableHtml({
        caption: "Resolved Python package versions",
        head: ["Package", { label: "Version", numeric: true }],
        rows,
      })
    );
    const files = DATA.repro.files.map((item) => ({
      cells: [
        cell(`<span class="mono">${esc(item.path)}</span>`, ""),
        cell(`<span class="mono">${esc(item.sha256)}</span>`, "SHA-256"),
        cell(int(item.bytes), "Bytes", true),
        cell(esc(item.shape), "Shape", true),
      ],
    }));
    setHtml(
      "files-table",
      tableHtml({
        caption: "Data file checksums and shapes",
        head: ["File", "SHA-256", { label: "Bytes", numeric: true }, { label: "Shape", numeric: true }],
        rows: files,
      })
    );
    const captured = DATA.repro.capturedAt ? String(DATA.repro.capturedAt).replace("T", " ").slice(0, 16) : "—";
    setText("captured-at", captured);
  }

  function renderReferences() {
    const list = document.getElementById("reference-list");
    if (!list) return;
    list.innerHTML = DATA.meta.citations
      .map((citation) => `<li>${esc(citation.label)} <a href="${esc(citation.url)}" target="_blank" rel="noopener noreferrer">${esc(citation.url)}</a></li>`)
      .join("");
  }

  function renderCvDiagram() {
    const host = document.getElementById("cv-diagram");
    if (!host) return;
    const outer = DATA.protocol.outerFolds || 5;
    const repeats = DATA.protocol.repeats || 5;
    const inner = DATA.protocol.innerFolds || 3;
    let html = `<div class="cv-axis" aria-hidden="true"><span></span>${Array.from({ length: outer }, (_, index) => `<span>Fold ${index + 1}</span>`).join("")}</div>`;
    for (let repeat = 0; repeat < repeats; repeat += 1) {
      html += `<div class="cv-row">${`<span class="cv-repeat">Repeat ${repeat + 1}</span>`}`;
      for (let fold = 0; fold < outer; fold += 1) {
        const isTest = fold === repeat % outer;
        html += `<span class="cv-cell ${isTest ? "is-test" : "is-train"}" aria-hidden="true"></span>`;
      }
      html += "</div>";
    }
    html += `<div class="cv-inner"><p>Inside every training block: an inner ${inner}-fold search. The outer test block is never touched.</p><div class="cv-inner-cells" aria-hidden="true">${Array.from({ length: inner }, () => "<span></span>").join("")}</div></div>`;
    html += `<div class="cv-legend" aria-hidden="true"><span><i class="cv-key cv-key-train"></i>outer train</span><span><i class="cv-key cv-key-test"></i>outer test</span><span><i class="cv-key cv-key-train"></i>inner folds inside train</span></div>`;
    host.innerHTML = html;
    host.setAttribute("role", "img");
    host.setAttribute(
      "aria-label",
      `Diagram of ${outer} outer folds repeated ${repeats} times, with one test block per repeat and an inner ${inner}-fold search inside each training block.`
    );
  }

  function init() {
    bindValues();
    applyAvailability();
    renderBaseline();
    renderAblationTable();
    renderSharedTable();
    renderExternalTable();
    renderChestPainTable();
    renderCalibrationTable();
    renderPrevalenceTable();
    renderTierTable();
    renderConformalTable();
    renderVersions();
    renderReferences();
    renderCvDiagram();
  }

  window.CARPUI = {
    DATA,
    $,
    $$,
    esc,
    fmt,
    pct,
    signed,
    signedPoints,
    int,
    cell,
    tableHtml,
    valueCell,
    ciCell,
    pctCiCell,
    markerKey,
    mountChart,
    setText,
    setHtml,
  };

  init();
})();
