/* Inline SVG charts, part 2: direction, calibration, uncertainty and SHAP. */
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
  const signedPoints = (value) => {
    if (value === null || value === undefined || Number.isNaN(Number(value))) return "—";
    const number = Number(value) * 100;
    if (Math.abs(number) < 0.05) return "0.0 pts";
    return `${number > 0 ? "+" : "−"}${Math.abs(number).toFixed(1)} pts`;
  };
  const esc = (value) =>
    String(value).replace(/[&<>"']/g, (char) => ({
      "&": "&amp;",
      "<": "&lt;",
      ">": "&gt;",
      '"': "&quot;",
      "'": "&#39;",
    }[char]));
  const n = (value) => String(Math.round(Number(value) * 10) / 10);

  let uid = 100;

  function svg(width, height, title, desc, body) {
    const id = `figure2-${++uid}`;
    return `<svg viewBox="0 0 ${n(width)} ${n(height)}" width="${n(width)}" height="${n(height)}" role="img" aria-labelledby="${id}-title ${id}-desc" class="figure-svg"><title id="${id}-title">${esc(title)}</title><desc id="${id}-desc">${esc(desc)}</desc>${body}</svg>`;
  }

  function txt(x, y, value, options = {}) {
    const { size = 11, anchor = "start", cls = "", weight = "", serif = false } = options;
    const classes = [cls, serif ? "serif" : ""].filter(Boolean).join(" ");
    return `<text x="${n(x)}" y="${n(y)}" font-size="${size}" text-anchor="${anchor}"${classes ? ` class="${classes}"` : ""}${weight ? ` font-weight="${weight}"` : ""}>${esc(value)}</text>`;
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
    const lo = Math.max(0, Math.floor((min - step * 0.12) / step) * step);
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
    if (title) body += txt(right, bottom + 30, title, { anchor: "end", size: 9.5, cls: "muted" });
    return body;
  }

  function chartChestPain(width) {
    const rows = DATA.shared.chestPain;
    const left = width < 560 ? 94 : 112;
    const right = width < 620 ? width - 78 : width - 92;
    const top = 26;
    const bottom = 46;
    const rowHeight = 62;
    const height = top + rows.length * rowHeight + bottom;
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
    rows.forEach((row, index) => {
      const y = top + index * rowHeight + rowHeight / 2;
      const reversal = row.rateDifference < 0;
      body += txt(left - 10, y - 1, row.siteLabel, { anchor: "end", size: 11 });
      if (width >= 620) {
        body += txt(left - 10, y + 11, `n ${row.nHigh} / ${row.nLow}`, {
          anchor: "end",
          size: 9,
          cls: "muted",
        });
      }
      if (!row.reliable) {
        body += txt(left - 10, y + (width >= 620 ? 23 : 11), "unreliable", {
          anchor: "end",
          size: 9,
          cls: "red",
        });
      }
      body += line(
        x(row.rateLow),
        y,
        x(row.rateHigh),
        y,
        row.reliable ? (reversal ? "line-red" : "line-ink") : "line-red dash"
      );
      body += marker("circle", x(row.rateLow), y, row.reliable ? "marker marker-ink" : "marker marker-red");
      body += marker("circle", x(row.rateHigh), y, row.reliable ? "marker marker-open" : "marker-open-red");
      if (width >= 620) {
        body += txt(x(row.rateHigh), y - 13, pct(row.rateHigh), {
          anchor: x(row.rateHigh) > right - 28 ? "end" : "middle",
          size: 9.5,
          cls: "muted",
        });
        body += txt(x(row.rateLow), y + 21, pct(row.rateLow), {
          anchor: x(row.rateLow) > right - 28 ? "end" : "middle",
          size: 9.5,
          cls: "muted",
        });
      }
      body += txt(right + 8, y + 4, signedPoints(row.rateDifference), {
        size: 9.5,
        cls: row.reliable && !reversal ? "muted" : "red",
      });
    });
    return svg(
      width,
      height,
      "Typical chest pain and CAD share by site",
      "Paired dots show the CAD share among patients with typical chest pain and without it. A red connecting line means the direction reverses. A dashed line marks an unreliable site; Switzerland is marked unreliable.",
      body
    );
  }

  function chartCalibration(width) {
    const rows = DATA.recalibration.sites;
    const left = width < 560 ? 92 : 112;
    const right = width < 720 ? width - 26 : width - 196;
    const top = 28;
    const bottom = 46;
    const rowHeight = 76;
    const height = top + rows.length * rowHeight + bottom;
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
      title: "mean predicted probability",
    });
    rows.forEach((row, index) => {
      const y = top + index * rowHeight + rowHeight / 2;
      body += txt(left - 10, y + 2, row.label, { anchor: "end", size: 11 });
      if (!row.reliable) {
        body += txt(left - 10, y + 15, "not usable", { anchor: "end", size: 9, cls: "red" });
      }
      body += line(x(row.observed), y - 16, x(row.observed), y + 16, "observed-line");
      body += line(x(row.beforeLow), y - 8, x(row.beforeHigh), y - 8, row.reliable ? "ci-soft" : "ci-red");
      body += line(x(row.afterLow), y + 8, x(row.afterHigh), y + 8, row.reliable ? "ci-soft" : "ci-red");
      body += line(
        x(row.before),
        y,
        x(row.after),
        y,
        row.reliable ? "line-ink" : "line-red dash"
      );
      body += marker(
        "circle",
        x(row.before),
        y,
        row.reliable ? "marker marker-open" : "marker marker-open-red"
      );
      body += marker(
        "circle",
        x(row.after),
        y,
        row.reliable ? "marker marker-ink" : "marker marker-red"
      );
      if (width >= 860) {
        body += txt(
          right + 10,
          y + 4,
          `${pct(row.before)} → ${pct(row.after)} · obs ${pct(row.observed)}`,
          { size: 9.5, cls: row.reliable ? "muted" : "red" }
        );
      } else if (width >= 620) {
        body += txt(right + 10, y + 4, `obs ${pct(row.observed)}`, {
          size: 9.5,
          cls: row.reliable ? "muted" : "red",
        });
      }
    });
    return svg(
      width,
      height,
      "Predicted and observed CAD share before and after recalibration",
      "Hollow points are predictions before recalibration. Filled points are after. The vertical rule is the observed CAD share. Switzerland is marked unreliable.",
      body
    );
  }

  function chartAgeBands(width) {
    const rows = DATA.conformal.ageBands;
    const overall = DATA.conformal.overall;
    const left = width < 560 ? 94 : 116;
    const right = width < 620 ? width - 64 : width - 164;
    const top = 24;
    const bottom = 46;
    const rowHeight = 58;
    const height = top + rows.length * rowHeight + bottom;
    const plotBottom = height - bottom;
    const domain = { lo: 0, hi: 0.5 };
    const x = (value) => left + (value / domain.hi) * (right - left);
    let body = axis({
      left,
      right,
      top,
      bottom: plotBottom,
      ticks: [0, 0.1, 0.2, 0.3, 0.4, 0.5],
      xFor: x,
      format: (tick) => pct(tick, 0),
      title: "share with both labels",
    });
    rows.forEach((row, index) => {
      const y = top + index * rowHeight + rowHeight / 2;
      const label =
        row.subgroup === "<50"
          ? "Under 50"
          : row.subgroup === ">60"
            ? "Over 60"
            : row.subgroup === "50-60"
              ? "50–60"
              : row.subgroup;
      body += txt(left - 10, y + 4, label, { anchor: "end", size: 11 });
      body += rect(x(0), y - 7, x(0.5) - x(0), 14, "bar-track");
      body += rect(x(0), y - 7, x(row.uncertain) - x(0), 14, "bar-ink");
      body += line(x(row.uncertainLow), y, x(row.uncertainHigh), y, "ci");
      body += txt(x(row.uncertainHigh) + 8, y + 4, pct(row.uncertain), {
        size: 10,
        cls: "muted",
      });
      if (width >= 760) {
        body += txt(x(row.uncertainHigh) + 48, y + 4, `[${pct(row.uncertainLow)}, ${pct(row.uncertainHigh)}]`, {
          size: 9.5,
          cls: "muted",
        });
      }
    });
    body += line(x(overall.uncertain), top - 4, x(overall.uncertain), top + rows.length * rowHeight - 10, "tick-line dash");
    if (width >= 620) {
      body += txt(x(overall.uncertain) + 4, top - 9, `overall ${pct(overall.uncertain)}`, {
        size: 9,
        cls: "muted",
      });
    }
    return svg(
      width,
      height,
      "Uncertain predictions by age band",
      "Bars show the share of conformal prediction sets containing both labels, with 95 percent confidence intervals. The dashed line is the overall share.",
      body
    );
  }

  function shapRows(model) {
    return DATA.shap.stability
      .filter((row) => row.model === model)
      .sort((a, b) => a.rank_overall - b.rank_overall)
      .slice(0, 10);
  }

  function chartShap(width, model = "logreg") {
    const modelInfo = DATA.shap.models.find((item) => item.id === model) || DATA.shap.models[0];
    const rows = shapRows(model);
    const max = Math.max(...rows.map((row) => row.ci_high));
    const scale = niceScale(0, max * 1.02, 5);
    const left = width < 560 ? 142 : 190;
    const right = width < 620 ? width - 24 : width - 208;
    const valueX = right + 8;
    const foldX = width - 42;
    const top = 26;
    const bottom = 42;
    const rowHeight = 30;
    const height = top + rows.length * rowHeight + bottom;
    const plotBottom = height - bottom;
    const x = (value) => left + ((value - 0) / (scale.hi - 0)) * (right - left);
    let body = axis({
      left,
      right,
      top,
      bottom: plotBottom,
      ticks: scale.ticks,
      xFor: x,
      format: (tick) => tick.toFixed(scale.digits),
      title: `mean |SHAP| · ${modelInfo.scale}`,
    });
    if (width >= 620) {
      body += txt(valueX, top - 9, "mean", { anchor: "start", size: 9, cls: "muted" });
      body += txt(foldX, top - 9, "top-10 folds", { anchor: "middle", size: 9, cls: "muted" });
    }
    rows.forEach((row, index) => {
      const y = top + index * rowHeight + rowHeight / 2;
      body += txt(left - 10, y + 4, row.feature, { anchor: "end", size: width < 560 ? 10 : 11 });
      body += line(x(row.ci_low), y, x(row.ci_high), y, "ci");
      body += marker("circle", x(row.mean_abs_shap), y, "marker marker-ink");
      if (width >= 620) {
        body += txt(valueX, y + 4, fmt(row.mean_abs_shap), { size: 9.5, cls: "muted" });
        body += txt(foldX, y + 4, `${row.top10_count}/${row.n_folds}`, {
          anchor: "middle",
          size: 9.5,
          cls: row.top10_count === row.n_folds ? "muted" : "red",
        });
      }
    });
    return svg(
      width,
      height,
      `Mean absolute SHAP for ${modelInfo.label}`,
      `Top ten features by mean absolute SHAP, with 95 percent fold intervals. Values are on the ${modelInfo.scale} scale.`,
      body
    );
  }

  function chartShapDomains(width, model = "logreg") {
    const modelInfo = DATA.shap.models.find((item) => item.id === model) || DATA.shap.models[0];
    const rows = DATA.shap.domains
      .filter((row) => row.model === model)
      .sort((a, b) => b.mean_share - a.mean_share);
    const max = Math.max(...rows.map((row) => row.ci_high));
    const scale = niceScale(0, max * 1.05, 5);
    const left = width < 560 ? 106 : 126;
    const right = width < 560 ? width - 96 : width - 104;
    const valueX = right + 8;
    const top = 24;
    const bottom = 44;
    const rowHeight = 42;
    const height = top + rows.length * rowHeight + bottom;
    const plotBottom = height - bottom;
    const x = (value) => left + (value / scale.hi) * (right - left);
    let body = axis({
      left,
      right,
      top,
      bottom: plotBottom,
      ticks: scale.ticks,
      xFor: x,
      format: (tick) => pct(tick, 0),
      title: "share of attribution",
    });
    body += txt(valueX, top - 9, "share", { size: 9, cls: "muted" });
    rows.forEach((row, index) => {
      const y = top + index * rowHeight + rowHeight / 2;
      body += txt(left - 10, y + 4, row.domain_label, { anchor: "end", size: 10.5 });
      body += rect(x(0), y - 5, x(row.mean_share) - x(0), 10, "bar-ink");
      body += line(x(row.ci_low), y, x(row.ci_high), y, "ci");
      body += txt(valueX, y + 4, pct(row.mean_share), { size: 9.5, cls: "muted" });
    });
    return svg(
      width,
      height,
      `Attribution share by domain for ${modelInfo.label}`,
      "Horizontal bars show each clinical domain's share of mean absolute SHAP, with 95 percent fold intervals.",
      body
    );
  }

  window.CARPCharts = Object.assign(window.CARPCharts || {}, {
    chestPain: chartChestPain,
    calibration: chartCalibration,
    ageBands: chartAgeBands,
    shap: chartShap,
    shapDomains: chartShapDomains,
  });
})();
