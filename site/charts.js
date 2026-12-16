/* Inline SVG charts, part 1: shared drawing helpers and four figures. */
(() => {
  "use strict";

  const DATA = window.DATA;
  if (!DATA) return;

  const fmt = (value, digits = 3) => {
    if (value === null || value === undefined || Number.isNaN(Number(value))) return "—";
    return Number(value).toFixed(digits);
  };
  const pct = (value, digits = 1) => {
    if (value === null || value === undefined || Number.isNaN(Number(value))) return "—";
    return `${(Number(value) * 100).toFixed(digits)}%`;
  };
  const int = (value) =>
    value === null || value === undefined ? "—" : Number(value).toLocaleString("en-US");
  const esc = (value) =>
    String(value).replace(/[&<>"']/g, (char) => ({
      "&": "&amp;",
      "<": "&lt;",
      ">": "&gt;",
      '"': "&quot;",
      "'": "&#39;",
    }[char]));
  const n = (value) => {
    const rounded = Math.round(Number(value) * 10) / 10;
    return String(rounded);
  };

  let uid = 0;

  function svg(width, height, title, desc, body) {
    const id = `figure-${++uid}`;
    return `<svg viewBox="0 0 ${n(width)} ${n(height)}" width="${n(width)}" height="${n(height)}" role="img" aria-labelledby="${id}-title ${id}-desc" class="figure-svg"><title id="${id}-title">${esc(title)}</title><desc id="${id}-desc">${esc(desc)}</desc>${body}</svg>`;
  }

  function txt(x, y, value, options = {}) {
    const {
      size = 11,
      anchor = "start",
      cls = "",
      weight = "",
      serif = false,
    } = options;
    const classes = [cls, serif ? "serif" : ""].filter(Boolean).join(" ");
    const weightAttr = weight ? ` font-weight="${weight}"` : "";
    return `<text x="${n(x)}" y="${n(y)}" font-size="${size}" text-anchor="${anchor}"${classes ? ` class="${classes}"` : ""}${weightAttr}>${esc(value)}</text>`;
  }

  function line(x1, y1, x2, y2, cls = "") {
    return `<line x1="${n(x1)}" y1="${n(y1)}" x2="${n(x2)}" y2="${n(y2)}"${cls ? ` class="${cls}"` : ""}/>`;
  }

  function rect(x, y, width, height, cls = "") {
    return `<rect x="${n(x)}" y="${n(y)}" width="${n(Math.max(width, 0))}" height="${n(height)}"${cls ? ` class="${cls}"` : ""}/>`;
  }

  function marker(shape, x, y, cls, radius = 4) {
    if (shape === "square") {
      return `<rect x="${n(x - radius)}" y="${n(y - radius)}" width="${n(radius * 2)}" height="${n(radius * 2)}" class="${cls}"/>`;
    }
    if (shape === "diamond") {
      return `<polygon points="${n(x)},${n(y - radius - 1)} ${n(x + radius + 1)},${n(y)} ${n(x)},${n(y + radius + 1)} ${n(x - radius - 1)},${n(y)}" class="${cls}"/>`;
    }
    return `<circle cx="${n(x)}" cy="${n(y)}" r="${n(radius)}" class="${cls}"/>`;
  }

  function niceScale(min, max, count = 5) {
    const span = Math.max(max - min, 1e-9);
    const raw = span / Math.max(count - 1, 1);
    const magnitude = Math.pow(10, Math.floor(Math.log10(raw)));
    const normalized = raw / magnitude;
    const step =
      (normalized <= 1 ? 1 : normalized <= 2 ? 2 : normalized <= 2.5 ? 2.5 : normalized <= 5 ? 5 : 10) *
      magnitude;
    const lo = Math.floor((min - step * 0.12) / step) * step;
    const hi = Math.ceil((max + step * 0.12) / step) * step;
    const ticks = [];
    for (let value = lo; value <= hi + step * 1e-6; value += step) {
      ticks.push(Number(value.toFixed(10)));
    }
    const stepText = Number(step.toPrecision(12)).toString();
    const digits = (stepText.split(".")[1] || "").length;
    return { lo, hi, ticks, digits, step };
  }

  function axis({ left, right, top, bottom, ticks, xFor, format, title }) {
    let body = "";
    ticks.forEach((tick) => {
      const x = xFor(tick);
      body += line(x, top, x, bottom, "grid-line");
      body += txt(x, bottom + 15, format(tick), { anchor: "middle", size: 9.5, cls: "muted" });
    });
    body += line(left, bottom, right, bottom, "axis-line");
    if (title) {
      body += txt(right, bottom + 30, title, { anchor: "end", size: 9.5, cls: "muted" });
    }
    return body;
  }

  function chartPrevalence(width) {
    const cohorts = [
      { label: "ZAS", n: DATA.cohorts.zas.n, rate: DATA.cohorts.zas.rate },
      ...DATA.cohorts.hd.sites.map((site) => ({
        label: site.label,
        n: site.n,
        rate: site.rate,
      })),
    ];
    const left = width < 560 ? 92 : 122;
    const right = width - (width < 560 ? 54 : 94);
    const top = 18;
    const bottom = 44;
    const rowHeight = 34;
    const height = top + cohorts.length * rowHeight + bottom;
    const plotBottom = height - bottom;
    const x = (value) => left + value * (right - left);
    let body = axis({
      left,
      right,
      top,
      bottom: plotBottom,
      ticks: [0, 0.25, 0.5, 0.75, 1],
      xFor: x,
      format: (tick) => pct(tick, 0),
      title: "CAD share",
    });
    cohorts.forEach((cohort, index) => {
      const y = top + index * rowHeight + rowHeight / 2;
      body += txt(left - 10, y + 4, cohort.label, { anchor: "end", size: 11 });
      body += rect(x(0), y - 7, right - left, 14, "bar-track");
      body += rect(x(0), y - 7, x(cohort.rate) - x(0), 14, "bar-ink");
      body += txt(x(cohort.rate) + 7, y + 4, pct(cohort.rate), { size: 10.5, cls: "muted" });
      if (width >= 620) {
        body += txt(right + 8, y + 4, `n ${int(cohort.n)}`, { size: 9.5, cls: "muted" });
      }
    });
    const desc = cohorts
      .map((cohort) => `${cohort.label}: ${pct(cohort.rate)} of ${int(cohort.n)} patients`)
      .join("; ");
    return svg(
      width,
      height,
      "CAD share by cohort",
      `Horizontal bars of CAD prevalence. ${desc}.`,
      body
    );
  }

  function chartAblation(width) {
    const sets = DATA.ablation.featureSets;
    const models = DATA.ablation.models;
    const rows = DATA.ablation.rows;
    const left = width < 600 ? 116 : 192;
    const right = width < 620 ? width - 18 : width - 64;
    const top = 28;
    const bottom = 46;
    const rowHeight = 58;
    const height = top + sets.length * rowHeight + bottom;
    const plotBottom = height - bottom;
    const domain = { lo: 0.82, hi: 0.96 };
    const x = (value) => left + ((value - domain.lo) / (domain.hi - domain.lo)) * (right - left);
    const ticks = [0.82, 0.86, 0.9, 0.94];
    const short = {
      A_demo_symptoms: "A · demographics",
      B_plus_ecg: "B · +ECG",
      C_plus_lab_echo: "C · +lab/echo",
      D_all: "D · all",
    };
    let body = axis({
      left,
      right,
      top,
      bottom: plotBottom,
      ticks,
      xFor: x,
      format: (tick) => tick.toFixed(2),
      title: "ROC-AUC",
    });
    const shapes = { logreg: "circle", random_forest: "square", xgboost: "diamond" };
    sets.forEach((set, setIndex) => {
      const y = top + setIndex * rowHeight + rowHeight / 2;
      const label = width < 680 ? short[set.id] || set.id : set.label;
      body += txt(left - 10, y + 4, label, { anchor: "end", size: width < 680 ? 10.5 : 11 });
      models.forEach((model, modelIndex) => {
        const row = rows.find((item) => item.feature_set === set.id && item.model === model.id);
        if (!row) return;
        const offset = (modelIndex - 1) * 11;
        body += line(x(row.ci_low), y + offset, x(row.ci_high), y + offset, "ci");
        body += marker(shapes[model.id] || "circle", x(row.value), y + offset, "marker marker-ink");
        if (width >= 740) {
          body += txt(x(row.ci_high) + 6, y + offset + 3.5, fmt(row.value), {
            size: 9.5,
            cls: "muted",
          });
        }
      });
    });
    return svg(
      width,
      height,
      "ROC-AUC by feature set and model",
      `Four feature sets, three models, with 95 percent confidence intervals. ${sets.map((set) => set.label).join("; ")}.`,
      body
    );
  }

  function chartLeakage(width, metric = "roc_auc") {
    const variants = DATA.leakage.variants;
    const models = DATA.leakage.models;
    const rows = DATA.leakage.rows.filter((row) => row.metric === metric);
    const values = rows.flatMap((row) => [row.ci_low, row.ci_high]);
    const scale = niceScale(Math.min(...values), Math.max(...values), 5);
    const left = width < 560 ? 128 : 196;
    const right = width < 620 ? width - 22 : width - 62;
    const top = 26;
    const bottom = 46;
    const rowHeight = 62;
    const height = top + variants.length * rowHeight + bottom;
    const plotBottom = height - bottom;
    const x = (value) => left + ((value - scale.lo) / (scale.hi - scale.lo)) * (right - left);
    const shapes = { logreg: "circle", random_forest: "square", xgboost: "diamond" };
    const metricLabel = DATA.leakage.metrics.find((item) => item.id === metric)?.label || metric;
    let body = axis({
      left,
      right,
      top,
      bottom: plotBottom,
      ticks: scale.ticks,
      xFor: x,
      format: (tick) => tick.toFixed(scale.digits),
      title: metricLabel,
    });
    let dotIndex = 0;
    variants.forEach((variant, index) => {
      const y = top + index * rowHeight + rowHeight / 2;
      const label = width < 600 ? variant.short : variant.label;
      body += txt(left - 10, y - 1, label, {
        anchor: "end",
        size: 11,
        weight: variant.id === "CORRECT" ? "500" : "",
      });
      if (variant.leaky) {
        body += txt(left - 10, y + 11, "not an estimate", { anchor: "end", size: 9, cls: "red" });
      } else if (variant.id === "SMOTE_IN_FOLDS") {
        body += txt(left - 10, y + 11, "valid sensitivity", {
          anchor: "end",
          size: 9,
          cls: "muted",
        });
      } else {
        body += txt(left - 10, y + 11, "reference", { anchor: "end", size: 9, cls: "muted" });
      }
      models.forEach((model, modelIndex) => {
        const row = rows.find((item) => item.variant === variant.id && item.model === model.id);
        if (!row) return;
        const offset = (modelIndex - 1) * 13;
        const ciClass = variant.leaky ? "ci-red" : "ci";
        const markerClass = variant.leaky
          ? "marker marker-red"
          : variant.id === "SMOTE_IN_FOLDS"
            ? "marker marker-open"
            : "marker marker-ink";
        body += line(x(row.ci_low), y + offset, x(row.ci_high), y + offset, ciClass);
        body += `<g class="dot-settle" style="animation-delay:${dotIndex * 15}ms">${marker(
          shapes[model.id] || "circle",
          x(row.value),
          y + offset,
          markerClass
        )}</g>`;
        dotIndex += 1;
        if (width >= 780) {
          body += txt(x(row.ci_high) + 6, y + offset + 3.5, fmt(row.value), {
            size: 9.5,
            cls: variant.leaky ? "red" : "muted",
          });
        }
      });
    });
    const desc = `Five pipeline orders by three models for ${metricLabel}. Ink is valid; red variants are intentionally leaky and are not performance estimates.`;
    return svg(
      width,
      height,
      `${metricLabel} by pipeline order`,
      desc,
      body
    );
  }

  function chartExternal(width) {
    const sites = DATA.external.sites;
    const pooled = DATA.external.pooled;
    const left = width < 560 ? 96 : 112;
    const right = width < 700 ? width - 24 : width - 214;
    const top = 32;
    const bottom = 46;
    const rowHeight = 58;
    const gap = 16;
    const height = top + sites.length * rowHeight + gap + rowHeight + bottom;
    const plotBottom = height - bottom;
    const domain = { lo: 0.2, hi: 0.85 };
    const x = (value) => left + ((value - domain.lo) / (domain.hi - domain.lo)) * (right - left);
    const ticks = [0.2, 0.4, 0.6, 0.8];
    let body = axis({
      left,
      right,
      top,
      bottom: plotBottom,
      ticks,
      xFor: x,
      format: (tick) => tick.toFixed(1),
      title: "ROC-AUC",
    });
    if (DATA.external.mean !== null && width >= 660) {
      body += line(x(DATA.external.mean), top, x(DATA.external.mean), top + sites.length * rowHeight - 4, "tick-line dash");
      body += txt(x(DATA.external.mean) + 4, top - 7, `site mean ${fmt(DATA.external.mean)}`, {
        size: 9.5,
        cls: "muted",
      });
    }
    sites.forEach((site, index) => {
      const y = top + index * rowHeight + rowHeight / 2;
      body += txt(left - 10, y + 4, site.label, { anchor: "end", size: 11 });
      if (!site.reliable) {
        body += txt(left - 10, y + 16, width < 560 ? `${site.nNormals} normals` : `${site.nNormals} normal patients`, {
          anchor: "end",
          size: 9,
          cls: "red",
        });
      }
      body += line(x(site.aucLow), y, x(site.aucHigh), y, site.reliable ? "ci" : "ci-red");
      body += marker(
        "circle",
        x(site.auc),
        y,
        site.reliable ? "marker marker-ink" : "marker-open-red"
      );
      if (width >= 720) {
        body += txt(x(site.aucHigh) + 8, y + 4, `${fmt(site.auc)} [${fmt(site.aucLow)}, ${fmt(site.aucHigh)}]`, {
          size: 9.5,
          cls: site.reliable ? "muted" : "red",
        });
      }
    });
    if (pooled) {
      const y = top + sites.length * rowHeight + gap + rowHeight / 2;
      body += line(left, y - rowHeight / 2 + 2, right, y - rowHeight / 2 + 2, "grid-line");
      body += txt(left - 10, y + 4, pooled.label, { anchor: "end", size: 11, weight: "500" });
      body += line(x(pooled.aucLow), y, x(pooled.aucHigh), y, "ci");
      body += marker("circle", x(pooled.auc), y, "marker marker-ink");
      if (width >= 720) {
        body += txt(x(pooled.aucHigh) + 8, y + 4, `${fmt(pooled.auc)} [${fmt(pooled.aucLow)}, ${fmt(pooled.aucHigh)}]`, {
          size: 9.5,
          cls: "muted",
        });
      }
    }
    return svg(
      width,
      height,
      "ROC-AUC by target site",
      "Logistic regression on five shared features. Each site has a point and 95 percent confidence interval. Switzerland is marked unreliable because it has only eight normal patients. Pooled Heart Disease is shown separately.",
      body
    );
  }

  window.CARPCharts = Object.assign(window.CARPCharts || {}, {
    prevalence: chartPrevalence,
    ablation: chartAblation,
    leakage: chartLeakage,
    external: chartExternal,
  });
})();
