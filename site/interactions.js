/* Charts, captions and the two interactive pieces: audit metric and patient slip. */
(() => {
  "use strict";

  const DATA = window.DATA;
  const UI = window.CARPUI;
  const charts = window.CARPCharts;
  if (!DATA || !UI || !charts) return;

  const { fmt, pct, signed, signedPoints, int, setText, setHtml, markerKey } = UI;

  const SHAPES = { logreg: "circle", random_forest: "square", xgboost: "diamond" };
  const MODEL_LABEL = Object.fromEntries(DATA.leakage.models.map((model) => [model.id, model.label]));
  const countWord = (value) =>
    ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"][Number(value)] ||
    String(value);

  function delta(value, metric) {
    if (value === null || value === undefined) return "—";
    if (metric === "roc_auc") return signed(value, 3);
    return `${value > 0 ? "+" : "−"}${Math.abs(value * 100).toFixed(1)} pts`;
  }

  function renderStaticKeys() {
    if (DATA.ablation.available) {
      setHtml(
        "ablation-key",
        markerKey(
          DATA.ablation.models.map((model) => ({
            shape: SHAPES[model.id] || "circle",
            cls: "marker marker-ink",
            label: model.short,
          }))
        ) + '<span class="key-red">bars are 95% CIs</span>'
      );
    }
    if (DATA.shared.available) {
      setHtml(
        "chestpain-key",
        markerKey([
          { shape: "circle", cls: "marker marker-open", label: "typical chest pain" },
          { shape: "circle", cls: "marker marker-ink", label: "without typical chest pain" },
        ]) +
          '<span class="key-red"><svg viewBox="0 0 20 12" width="26" height="12" aria-hidden="true"><line x1="2" y1="6" x2="18" y2="6" class="line-red"/></svg>direction reverses</span>'
      );
    }
    if (DATA.recalibration.available) {
      setHtml(
        "calibration-key",
        markerKey([
          { shape: "circle", cls: "marker marker-open", label: "before recalibration" },
          { shape: "circle", cls: "marker marker-ink", label: "after recalibration" },
        ]) +
          '<span><svg viewBox="0 0 20 12" width="26" height="12" aria-hidden="true"><line x1="10" y1="0" x2="10" y2="12" class="observed-line"/></svg>observed CAD share</span>'
      );
    }
  }

  function renderAblationCaption() {
    if (!DATA.ablation.available) return;
    const label = { B_plus_ecg: "ECG", C_plus_lab_echo: "lab and echo", D_all: "all four domains" };
    const shifts = DATA.ablation.shifts
      .map((shift) => `${signed(shift.shift, 3)} with ${label[shift.id] || shift.label}`)
      .join(", ");
    setText(
      "ablation-caption",
      `Set A averages ${fmt(DATA.ablation.baseMean)}. Mean AUC shifts ${shifts}. The average 95% interval half-width is ${fmt(DATA.ablation.meanHalfWidth)}, so none of these shifts separates the feature sets. The full model is not a demonstrated improvement on symptoms alone.`
    );
  }

  function renderExternalCaption() {
    if (!DATA.external.available) return;
    const pooled = DATA.external.pooled;
    let text = `The unweighted mean of the ${countWord(DATA.external.sites.length)} site AUCs is ${fmt(DATA.external.mean)}. Pooling the sites gives ${fmt(pooled.auc)} [${fmt(pooled.aucLow)}, ${fmt(pooled.aucHigh)}]; that estimate weights the larger sites more heavily. Excluding Switzerland, the reliable-site mean is ${fmt(DATA.external.meanReliable)}.`;
    text += ` The model is LogReg on the ${countWord(DATA.shared.features.length)} shared features.`;
    setText("external-caption", text);
  }

  function renderChestPainCaption() {
    if (!DATA.shared.available) return;
    const rows = Object.fromEntries(DATA.shared.chestPain.map((row) => [row.site, row]));
    const prevalence = DATA.shared.chestPainPrevalence;
    const parts = ["cleveland", "hungarian", "va"]
      .filter((site) => rows[site])
      .map((site) => `${rows[site].siteLabel} ${pct(rows[site].rateHigh)} vs ${pct(rows[site].rateLow)}`)
      .join("; ");
    const switzerland = rows.switzerland
      ? ` Switzerland has only ${rows.switzerland.nHigh} patients with typical chest pain and is unreliable.`
      : "";
    setText(
      "chestpain-caption",
      `Typical chest pain is present in ${pct(prevalence.zasRate)} of ZAS patients and ${pct(prevalence.hdRate)} of Heart Disease patients. In ZAS, CAD is ${pct(rows.zas.rateHigh)} with it and ${pct(rows.zas.rateLow)} without. It does not replicate: ${parts}.${switzerland}`
    );
  }

  function renderCalibrationCaption() {
    if (!DATA.recalibration.available) return;
    const gaps = DATA.recalibration.sites
      .map((row) => `${row.label} ${signedPoints(row.before - row.observed)}`)
      .join(", ");
    const largest = Math.max(
      ...DATA.recalibration.sites.map((row) => Math.abs(row.after - row.observed))
    );
    const switzerland = DATA.external.sites.find((site) => site.site === "switzerland");
    const caveat =
      switzerland && !switzerland.reliable
        ? ` Switzerland still rests on ${switzerland.nNormals} normal patients and is not a usable calibration result.`
        : "";
    setText(
      "calibration-caption",
      `Before recalibration, the mean predicted probability differs from the observed rate by ${gaps}. After recalibration, the largest absolute gap is ${(largest * 100).toFixed(1)} points.${caveat}`
    );
  }

  function renderAgeCaption() {
    if (!DATA.conformal.available) return;
    const rows = DATA.conformal.ageBands;
    const label = (id) => (id === "<50" ? "under 50" : id === ">60" ? "over 60" : "50–60");
    const uncertain = rows.map((row) => `${pct(row.uncertain)} ${label(row.subgroup)}`).join(", ");
    const accuracy = rows
      .map((row) => `${pct(row.accuracyNotFlagged)} ${label(row.subgroup)}`)
      .join(", ");
    setText(
      "age-caption",
      `Predictions containing both labels: ${uncertain}. Accuracy on unambiguous predictions: ${accuracy}. At a plain threshold of ${DATA.protocol.threshold}, overall accuracy is ${pct(DATA.conformal.overall.accuracyBase)}. Among the ${countWord(rows.length)} bands, the youngest has both the highest uncertain share and the lowest unambiguous accuracy.`
    );
  }

  // Static charts ------------------------------------------------------------

  UI.mountChart("prevalence-chart", (width) => charts.prevalence(width));
  UI.mountChart("ablation-chart", (width) => charts.ablation(width));
  UI.mountChart("external-chart", (width) => charts.external(width));
  UI.mountChart("chestpain-chart", (width) => charts.chestPain(width));
  UI.mountChart("calibration-chart", (width) => charts.calibration(width));
  UI.mountChart("age-chart", (width) => charts.ageBands(width));

  renderStaticKeys();
  renderAblationCaption();
  renderExternalCaption();
  renderChestPainCaption();
  renderCalibrationCaption();
  renderAgeCaption();

  // Leakage audit ------------------------------------------------------------

  const leakageState = { metric: "roc_auc" };
  let leakageChart = null;

  function leakageCaption() {
    const metric = leakageState.metric;
    const label = DATA.leakage.metrics.find((item) => item.id === metric)?.label || metric;
    const rows = DATA.leakage.rows.filter((row) => row.metric === metric);
    const correct = rows.find((row) => row.variant === "CORRECT" && row.model === "logreg");
    const inflation = DATA.leakage.inflation.filter((row) => row.metric === metric);
    const values = inflation.map((row) => row.inflation);
    const min = Math.min(...values);
    const max = Math.max(...values);
    const smote = inflation
      .filter((row) => row.wrong_variant === "WRONG_SMOTE_FIRST")
      .map((row) => row.inflation);
    const smoteMin = Math.min(...smote);
    const smoteMax = Math.max(...smote);
    const select = inflation
      .filter((row) => row.wrong_variant === "WRONG_SELECT_FIRST")
      .map((row) => row.inflation);
    const selectMin = Math.min(...select);
    const selectMax = Math.max(...select);
    const points = (value) => `${Math.abs(value * 100).toFixed(1)} pts`;
    const baseline =
      metric === "roc_auc"
        ? `${fmt(correct.value)} [${fmt(correct.ci_low)}, ${fmt(correct.ci_high)}]`
        : `${pct(correct.value)} [${pct(correct.ci_low)}, ${pct(correct.ci_high)}]`;
    let text = `The correct baseline is ${baseline}. The ${countWord(DATA.leakage.wrongCount)} wrong orders change ${label} by ${delta(min, metric)} to ${delta(max, metric)}.`;
    if (metric === "roc_auc") {
      text += ` SMOTE before the split alone adds ${fmt(smoteMin)} to ${fmt(smoteMax)} AUC. Selecting features before the split moves AUC by ${delta(selectMin, metric)} to ${delta(selectMax, metric)}, so the score barely changes here, but the selection still saw every label.`;
    } else if (metric === "accuracy") {
      text += ` SMOTE before the split alone adds ${points(smoteMin)} to ${points(smoteMax)}.`;
    } else {
      text += ` SMOTE before the split alone moves recall by ${delta(smoteMin, metric)} to ${delta(smoteMax, metric)}. Recall falls while AUC rises; the metrics disagree because the evaluation rows are contaminated.`;
    }
    return text;
  }

  function renderLeakageMeta() {
    const metric = DATA.leakage.metrics.find((item) => item.id === leakageState.metric);
    const label = metric ? metric.label : leakageState.metric;
    setText("audit-figure-label", `Fig. 4 · ${label} by pipeline order`);
    setText("audit-figure-note", "95% CI. Ink is valid; red is intentionally leaky.");
    setText("inflation-label", `Table 2 · ${label} inflation against the correct baseline`);
    setText("leakage-caption", leakageCaption());
    renderLeakageInflation();
    renderLeakageTable();
  }

  function renderLeakageInflation() {
    const metric = leakageState.metric;
    const rows = DATA.leakage.inflation.filter((row) => row.metric === metric);
    const models = DATA.leakage.models;
    const wrong = DATA.leakage.variants.filter((variant) => variant.leaky);
    const body = wrong.map((variant) => {
      const cells = [
        UI.cell(
          `<strong>${UI.esc(variant.label)}</strong><span class="cell-note red">not an estimate</span>`,
          ""
        ),
      ];
      models.forEach((model) => {
        const row = rows.find(
          (item) => item.wrong_variant === variant.id && item.model === model.id
        );
        if (!row) {
          cells.push(UI.cell("—", model.label, true));
          return;
        }
        const includesZero = row.ci_low <= 0 && row.ci_high >= 0;
        cells.push(
          UI.cell(
            `<span class="cell-value">${signed(row.inflation, 3)}</span><span class="cell-ci">${fmt(row.ci_low)}–${fmt(row.ci_high)}</span>${includesZero ? '<span class="cell-note">interval includes 0</span>' : ""}`,
            model.label,
            true
          )
        );
      });
      return { cells };
    });
    setHtml(
      "leakage-inflation",
      UI.tableHtml({
        caption: "Inflation against the correct baseline for the selected metric",
        head: [{ label: "Pipeline order" }, ...models.map((model) => ({ label: model.label, numeric: true }))],
        rows: body,
      })
    );
  }

  function renderLeakageTable() {
    const metric = leakageState.metric;
    const rows = DATA.leakage.rows.filter((row) => row.metric === metric);
    const variants = Object.fromEntries(DATA.leakage.variants.map((variant) => [variant.id, variant]));
    const body = DATA.leakage.variants
      .filter((variant) => rows.some((row) => row.variant === variant.id))
      .flatMap((variant) =>
        DATA.leakage.models
          .map((model) => ({
            variant,
            model,
            row: rows.find((item) => item.variant === variant.id && item.model === model.id),
          }))
          .filter((item) => item.row)
          .map(({ variant: itemVariant, model, row }) => ({
            cells: [
              UI.cell(`<strong>${UI.esc(itemVariant.label)}</strong>`, ""),
              UI.cell(UI.esc(model.label), "Model"),
              UI.cell(fmt(row.value), "Value", true),
              UI.cell(`${fmt(row.ci_low)}–${fmt(row.ci_high)}`, "95% CI", true),
              UI.cell(
                itemVariant.id === "CORRECT"
                  ? "Reference"
                  : itemVariant.leaky
                    ? "Intentionally leaky"
                    : "Valid sensitivity",
                "Status"
              ),
            ],
          }))
      );
    void variants;
    setHtml(
      "leakage-table",
      UI.tableHtml({
        caption: "All leakage-audit values for the selected metric",
        head: ["Pipeline order", "Model", { label: "Value", numeric: true }, { label: "95% CI", numeric: true }, "Status"],
        rows: body,
      })
    );
  }

  function setupLeakage() {
    if (!DATA.leakage.available) return;
    const host = document.getElementById("leakage-metrics");
    if (!host) return;
    host.innerHTML = DATA.leakage.metrics
      .map(
        (metric) =>
          `<button type="button" data-metric="${UI.esc(metric.id)}" aria-pressed="${metric.id === leakageState.metric}">${UI.esc(metric.label)}</button>`
      )
      .join("");
    host.addEventListener("click", (event) => {
      const button = event.target.closest("button[data-metric]");
      if (!button) return;
      leakageState.metric = button.dataset.metric;
      host.querySelectorAll("button").forEach((item) => {
        item.setAttribute("aria-pressed", String(item === button));
      });
      renderLeakageMeta();
      if (leakageChart) leakageChart.redraw();
    });
    leakageChart = UI.mountChart("leakage-chart", (width) =>
      charts.leakage(width, leakageState.metric)
    );
    setHtml(
      "leakage-key",
      markerKey(
        DATA.leakage.models.map((model) => ({
          shape: SHAPES[model.id] || "circle",
          cls: "marker marker-ink",
          label: model.label,
        }))
      ) +
        `<span><svg viewBox="0 0 20 12" width="26" height="12" aria-hidden="true">${markerGlyph("circle", "marker marker-ink")}</svg>filled = valid or reference</span>` +
        `<span><svg viewBox="0 0 20 12" width="26" height="12" aria-hidden="true">${markerGlyph("circle", "marker marker-open")}</svg>open = valid sensitivity</span>` +
        `<span class="key-red"><svg viewBox="0 0 20 12" width="26" height="12" aria-hidden="true">${markerGlyph("circle", "marker marker-red")}</svg>red = intentionally leaky</span>`
    );
    renderLeakageMeta();
  }

  function markerGlyph(shape, cls) {
    if (shape === "square") return `<rect x="7" y="3" width="6" height="6" class="${cls}"/>`;
    if (shape === "diamond") return `<polygon points="10,1 15,6 10,11 5,6" class="${cls}"/>`;
    return `<circle cx="10" cy="6" r="3.5" class="${cls}"/>`;
  }

  // SHAP ---------------------------------------------------------------------

  const shapState = { model: DATA.shap.available ? DATA.shap.models[0].id : "logreg" };
  let shapChart = null;
  let shapDomainChart = null;

  function shapModel() {
    return DATA.shap.models.find((model) => model.id === shapState.model) || DATA.shap.models[0];
  }

  function shapRows() {
    return DATA.shap.stability
      .filter((row) => row.model === shapState.model)
      .sort((a, b) => a.rank_overall - b.rank_overall)
      .slice(0, 10);
  }

  function renderShapMeta() {
    if (!DATA.shap.available) return;
    const model = shapModel();
    const rows = shapRows();
    const top = rows[0];
    const folds = rows[0] ? rows[0].n_folds : DATA.protocol.nFoldsStability;
    const stable = rows.filter((row) => row.top10_count === folds).length;
    setText("shap-figure-label", `Fig. 10 · Mean absolute SHAP, ${model.label}`);
    setText("shap-figure-note", `Top 10 features. 95% fold interval. ${model.scale} scale.`);
    setText(
      "shap-caption",
      `${top.feature} ranks first: mean |SHAP| ${fmt(top.mean_abs_shap)}, fold interval ${fmt(top.ci_low)}–${fmt(top.ci_high)}. ${stable} of the top 10 features stayed in the top 10 in all ${folds} folds. Values are on the ${model.scale} scale.`
    );
    const domains = DATA.shap.domains
      .filter((row) => row.model === shapState.model)
      .sort((a, b) => b.mean_share - a.mean_share);
    setText(
      "shap-domain-caption",
      domains
        .map(
          (row) =>
            `${row.domain_label} ${pct(row.mean_share)} [${pct(row.ci_low)}, ${pct(row.ci_high)}]`
        )
        .join(" · ")
    );
    setText(
      "shap-stability",
      `Across ${folds} fold models, pairwise rank correlation is ${fmt(model.pairwiseSpearmanMean)} (range ${fmt(model.pairwiseSpearmanMin)}–${fmt(model.pairwiseSpearmanMax)}), and top-10 overlap is ${fmt(model.top10JaccardMean)}. LogReg and random forest agree at Spearman ${fmt(model.crossModelSpearman)}; top-10 overlap ${fmt(model.crossModelJaccard)}.`
    );
    renderShapTable();
  }

  function renderShapTable() {
    if (!DATA.shap.available) return;
    const rows = shapRows().map((row) => ({
      cells: [
        UI.cell(`<strong>${UI.esc(row.feature)}</strong>`, ""),
        UI.cell(UI.esc(row.domain_label), "Domain"),
        UI.cell(UI.ciCell(row.mean_abs_shap, row.ci_low, row.ci_high), "Mean |SHAP| (95% fold interval)", true),
        UI.cell(fmt(row.mean_rank, 2), "Mean rank", true),
        UI.cell(`${row.top10_count}/${row.n_folds}`, "Top-10 folds", true),
      ],
    }));
    const featureTable = UI.tableHtml({
      caption: "Top ten SHAP features with fold stability",
      head: ["Feature", "Domain", { label: "Mean |SHAP| (95% fold interval)", numeric: true }, { label: "Mean rank", numeric: true }, { label: "Top-10 folds", numeric: true }],
      rows,
    });
    const modelLabels = Object.fromEntries(DATA.shap.models.map((model) => [model.id, model.label]));
    const domainRows = DATA.shap.domains.map((row) => ({
      cells: [
        UI.cell(UI.esc(modelLabels[row.model] || row.model), "Model"),
        UI.cell(UI.esc(row.domain_label), "Domain"),
        UI.cell(UI.pctCiCell(row.mean_share, row.ci_low, row.ci_high), "Share (95% fold interval)", true),
      ],
    }));
    const domainTable = UI.tableHtml({
      caption: "Share of mean absolute SHAP by domain and model",
      head: ["Model", "Domain", { label: "Share (95% fold interval)", numeric: true }],
      rows: domainRows,
    });
    setHtml("shap-table", featureTable + domainTable);
  }

  function setupShap() {
    if (!DATA.shap.available) return;
    const host = document.getElementById("shap-models");
    if (!host) return;
    host.innerHTML = DATA.shap.models
      .map(
        (model) =>
          `<button type="button" data-model="${UI.esc(model.id)}" aria-pressed="${model.id === shapState.model}">${UI.esc(model.label)}</button>`
      )
      .join("");
    host.addEventListener("click", (event) => {
      const button = event.target.closest("button[data-model]");
      if (!button) return;
      shapState.model = button.dataset.model;
      host.querySelectorAll("button").forEach((item) => {
        item.setAttribute("aria-pressed", String(item === button));
      });
      renderShapMeta();
      if (shapChart) shapChart.redraw();
      if (shapDomainChart) shapDomainChart.redraw();
    });
    shapChart = UI.mountChart("shap-chart", (width) => charts.shap(width, shapState.model));
    shapDomainChart = UI.mountChart("shap-domains", (width) =>
      charts.shapDomains(width, shapState.model)
    );
    renderShapMeta();
  }

  // Patient explorer ---------------------------------------------------------

  function setupExplorer() {
    if (!DATA.patients.available) return;
    const patients = DATA.patients.rows;
    const slider = document.getElementById("patient-range");
    const repeatHost = document.getElementById("repeat-buttons");
    const reveal = document.getElementById("reveal-truth");
    if (!slider || !repeatHost || !reveal) return;
    const state = { index: 0, repeat: 0, revealed: false };
    const totalRepeats = DATA.patients.repeats;
    slider.max = String(patients.length - 1);
    repeatHost.innerHTML = Array.from({ length: totalRepeats }, (_, index) => {
      return `<button type="button" data-repeat="${index}" aria-pressed="${index === 0}" aria-label="Repeat ${index + 1}">${index + 1}</button>`;
    }).join("");

    function labelSet(value) {
      if (value === "CAD") return "CAD only";
      if (value === "Normal") return "No CAD only";
      return "Both labels";
    }

    function labelTier(value) {
      if (value === "low") return "Low";
      if (value === "moderate") return "Moderate";
      return "High";
    }

    function render() {
      const patient = patients[state.index];
      const repeat = patient.repeats[state.repeat] || patient.repeats[0];
      const id = String(patient.id).padStart(3, "0");
      setText("patient-id", id);
      setText("slip-id", id);
      setText("slip-repeat", `Repeat ${state.repeat + 1} / ${totalRepeats}`);
      setText("slip-risk", pct(repeat.p, 1));
      setText("slip-tier", labelTier(patient.tier));
      setText("slip-set", labelSet(repeat.set));
      setText("slip-age", String(patient.ageBand).replace("-", "–"));
      const marker = document.getElementById("risk-marker");
      if (marker) marker.style.left = `calc(${Math.max(0, Math.min(100, Number(repeat.p) * 100))}% - 1px)`;
      const truth = document.getElementById("slip-truth");
      if (truth) {
        truth.textContent = state.revealed ? (patient.truth === 1 ? "CAD present" : "No CAD") : "Hidden";
        truth.classList.toggle("is-truth", state.revealed);
      }
      reveal.textContent = state.revealed ? "Hide true label" : "Reveal true label";
      reveal.setAttribute("aria-pressed", String(state.revealed));
      setText(
        "slip-note",
        state.revealed
          ? "True label revealed from the out-of-fold file. This is a demo row, not a diagnosis."
          : "The true label is in the OOF file. It is hidden until you ask for it."
      );
      repeatHost.querySelectorAll("button").forEach((button) => {
        button.setAttribute("aria-pressed", String(Number(button.dataset.repeat) === state.repeat));
      });
    }

    slider.addEventListener("input", () => {
      state.index = Math.max(0, Math.min(patients.length - 1, Number(slider.value)));
      state.revealed = false;
      render();
    });
    repeatHost.addEventListener("click", (event) => {
      const button = event.target.closest("button[data-repeat]");
      if (!button) return;
      state.repeat = Number(button.dataset.repeat);
      state.revealed = false;
      render();
    });
    reveal.addEventListener("click", () => {
      state.revealed = !state.revealed;
      render();
    });

    render();
  }

  setupLeakage();
  setupShap();
  setupExplorer();
})();
