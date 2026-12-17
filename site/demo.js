/* Interactive patient scorer. Uses the exported model parameters and the
 * pure-arithmetic scorer that the API and parity tests use. */
(function () {
  "use strict";

  var params = window.MODEL_PARAMS;
  var scoreApi = window.CARP_SCORE;
  if (!params || !scoreApi) {
    return;
  }

  var DOMAINS = [
    ["demographics", "Demographics"],
    ["symptoms_exam", "Symptoms and exam"],
    ["ecg", "ECG"],
    ["lab_echo", "Lab and echo"],
  ];
  var boundsByName = {};
  params.bounds.features.forEach(function (item) {
    boundsByName[item.name] = item;
  });
  var numericByName = {};
  params.preprocessing.numeric.forEach(function (item) {
    numericByName[item.name] = item;
  });
  var categoricalByName = {};
  params.preprocessing.categorical.forEach(function (item) {
    categoricalByName[item.name] = item;
  });

  var form = document.getElementById("patient-form");
  var fieldsRoot = document.getElementById("fields");
  var errorBox = document.getElementById("form-error");
  var pendingFrame = null;

  function slug(name) {
    return "f_" + name.replace(/[^A-Za-z0-9]+/g, "_");
  }

  function displayLabel(name) {
    var raw = (params.feature_labels && params.feature_labels[name]) || name;
    return raw.charAt(0).toUpperCase() + raw.slice(1);
  }

  function displayValue(name, value) {
    if (name === "Sex" && value === "Fmale") {
      return "Female (source spelling)";
    }
    if (value === "Y") {
      return "Yes";
    }
    if (value === "N") {
      return "No";
    }
    return String(value);
  }

  function cleanNumber(value) {
    return String(Math.round(Number(value) * 1000) / 1000);
  }

  function numericStep(bounds) {
    var span = bounds.max - bounds.min;
    var integerLike = [bounds.min, bounds.max, bounds.median].every(function (value) {
      return Number.isInteger(value);
    });
    if (integerLike && span > 12) {
      return 1;
    }
    return span <= 2 ? 0.01 : 0.1;
  }

  function makeNumericField(item, bounds) {
    var wrapper = document.createElement("div");
    wrapper.className = "field";
    var id = slug(item.name);
    var step = numericStep(bounds);

    var head = document.createElement("div");
    head.className = "field-head";
    var label = document.createElement("label");
    label.className = "field-label";
    label.htmlFor = id;
    label.textContent = displayLabel(item.name);
    var valueText = document.createElement("span");
    valueText.className = "field-value";
    valueText.id = id + "_value";
    head.appendChild(label);
    head.appendChild(valueText);

    var controls = document.createElement("div");
    controls.className = "field-controls";
    var range = document.createElement("input");
    range.type = "range";
    range.id = id;
    range.name = item.name;
    range.min = String(bounds.min);
    range.max = String(bounds.max);
    range.step = String(step);
    range.value = cleanNumber(item.median);
    range.setAttribute("aria-describedby", id + "_value");

    var number = document.createElement("input");
    number.type = "number";
    number.id = id + "_number";
    number.name = item.name + "__number";
    number.min = String(bounds.min);
    number.max = String(bounds.max);
    number.step = String(step);
    number.value = cleanNumber(item.median);
    number.setAttribute("aria-label", displayLabel(item.name) + " exact value");

    range.addEventListener("input", function () {
      number.value = range.value;
      valueText.textContent = range.value;
      scheduleRender();
    });
    number.addEventListener("input", function () {
      if (number.value !== "") {
        range.value = number.value;
        valueText.textContent = number.value;
      }
      scheduleRender();
    });

    controls.appendChild(range);
    controls.appendChild(number);
    wrapper.appendChild(head);
    wrapper.appendChild(controls);
    valueText.textContent = cleanNumber(item.median);
    return wrapper;
  }

  function makeCategoricalField(item) {
    var wrapper = document.createElement("div");
    wrapper.className = "field";
    var id = slug(item.name);
    var label = document.createElement("label");
    label.className = "field-label";
    label.htmlFor = id;
    label.textContent = displayLabel(item.name);

    var select = document.createElement("select");
    select.id = id;
    select.name = item.name;
    var seen = {};
    item.categories.forEach(function (category) {
      var value = String(category);
      seen[value] = true;
      var option = document.createElement("option");
      option.value = value;
      option.textContent = displayValue(item.name, value);
      select.appendChild(option);
    });
    if (!seen[item.mode]) {
      var fallback = document.createElement("option");
      fallback.value = String(item.mode);
      fallback.textContent = displayValue(item.name, item.mode);
      select.appendChild(fallback);
    }
    select.value = String(item.mode);
    select.addEventListener("change", scheduleRender);

    wrapper.appendChild(label);
    wrapper.appendChild(select);
    return wrapper;
  }

  function buildFields() {
    var used = params.bounds.features.filter(function (item) {
      return item.used_in_model !== false;
    });
    DOMAINS.forEach(function (entry, index) {
      var domain = entry[0];
      var title = entry[1];
      var features = used.filter(function (item) {
        return params.domain_by_feature[item.name] === domain;
      });
      if (!features.length) {
        return;
      }
      var details = document.createElement("details");
      details.className = "domain-block";
      details.open = index < 2;

      var summary = document.createElement("summary");
      var name = document.createElement("span");
      name.className = "domain-name";
      name.textContent = title;
      var count = document.createElement("span");
      count.className = "domain-count";
      count.textContent = features.length + " inputs";
      summary.appendChild(name);
      summary.appendChild(count);

      var grid = document.createElement("div");
      grid.className = "field-grid";
      features.forEach(function (item) {
        if (categoricalByName[item.name]) {
          grid.appendChild(makeCategoricalField(categoricalByName[item.name]));
        } else if (numericByName[item.name]) {
          grid.appendChild(makeNumericField(numericByName[item.name], item));
        }
      });

      details.appendChild(summary);
      details.appendChild(grid);
      fieldsRoot.appendChild(details);
    });

    var unused = params.bounds.features.filter(function (item) {
      return item.used_in_model === false;
    });
    if (unused.length) {
      var note = document.createElement("p");
      note.className = "small";
      note.style.marginTop = "12px";
      note.textContent =
        "Not scored: " +
        unused.map(function (item) { return item.name; }).join(", ") +
        " is constant in the training data and is dropped by the pipeline.";
      fieldsRoot.appendChild(note);
    }
  }

  function setNumeric(name, value) {
    var item = numericByName[name];
    if (!item) {
      return;
    }
    var range = document.getElementById(slug(name));
    var number = document.getElementById(slug(name) + "_number");
    var valueText = document.getElementById(slug(name) + "_value");
    if (value === null || value === undefined || value === "" || Number.isNaN(Number(value))) {
      number.value = "";
      valueText.textContent = "median";
      return;
    }
    var bounds = boundsByName[name];
    var bounded = Math.min(bounds.max, Math.max(bounds.min, Number(value)));
    var cleaned = cleanNumber(bounded);
    range.value = cleaned;
    number.value = cleaned;
    valueText.textContent = cleaned;
  }

  function setCategorical(name, value) {
    var item = categoricalByName[name];
    if (!item) {
      return;
    }
    var select = document.getElementById(slug(name));
    var text = value === null || value === undefined ? String(item.mode) : String(value);
    var exists = Array.prototype.some.call(select.options, function (option) {
      return option.value === text;
    });
    if (!exists) {
      var option = document.createElement("option");
      option.value = text;
      option.textContent = displayValue(name, text);
      select.appendChild(option);
    }
    select.value = text;
  }

  function applyPatient(patient) {
    params.preprocessing.numeric.forEach(function (item) {
      setNumeric(item.name, patient[item.name]);
    });
    params.preprocessing.categorical.forEach(function (item) {
      setCategorical(item.name, patient[item.name]);
    });
    scheduleRender();
  }

  function resetMedians() {
    var patient = {};
    params.preprocessing.numeric.forEach(function (item) {
      patient[item.name] = item.median;
    });
    params.preprocessing.categorical.forEach(function (item) {
      patient[item.name] = item.mode;
    });
    applyPatient(patient);
  }

  function readPatient() {
    var patient = {};
    params.preprocessing.numeric.forEach(function (item) {
      var number = document.getElementById(slug(item.name) + "_number");
      patient[item.name] = number.value === "" ? null : Number(number.value);
    });
    params.preprocessing.categorical.forEach(function (item) {
      var select = document.getElementById(slug(item.name));
      patient[item.name] = select.value;
    });
    return patient;
  }

  function validate(patient) {
    var errors = [];
    params.preprocessing.numeric.forEach(function (item) {
      var value = patient[item.name];
      if (value === null) {
        return;
      }
      var bounds = boundsByName[item.name];
      if (!Number.isFinite(value)) {
        errors.push(displayLabel(item.name) + " must be a number.");
      } else if (value < bounds.min || value > bounds.max) {
        errors.push(
          displayLabel(item.name) + " must be between " + bounds.min + " and " + bounds.max + "."
        );
      }
    });
    return errors;
  }

  function tierFor(risk) {
    if (risk < params.tiers.low_cutoff) {
      return "Low";
    }
    if (risk >= params.tiers.high_cutoff) {
      return "High";
    }
    return "Moderate";
  }

  function conformalFor(raw) {
    var q = params.conformal.q_hat;
    var includeCad = 1 - raw <= q;
    var includeNormal = raw <= q;
    var label = includeCad && includeNormal ? "both" : includeCad ? "CAD" : includeNormal ? "Normal" : "empty";
    return {
      label: label,
      uncertain: label === "both" || label === "empty",
    };
  }

  function factorRow(item, maxAbs) {
    var row = document.createElement("div");
    row.className = "factor-row";
    var name = document.createElement("span");
    name.className = "factor-name";
    name.textContent = displayLabel(item.feature) + " ";
    var value = document.createElement("span");
    value.className = "factor-value";
    value.textContent = item.imputed
      ? "imputed"
      : categoricalByName[item.feature]
        ? displayValue(item.feature, String(item.value))
        : cleanNumber(item.value);
    name.appendChild(value);

    var number = document.createElement("span");
    number.className = "factor-number";
    number.textContent = item.contribution.toFixed(3);

    var track = document.createElement("div");
    track.className = "factor-bar-track";
    var bar = document.createElement("span");
    bar.className = "factor-bar " + (item.contribution >= 0 ? "raising" : "lowering");
    bar.style.width = maxAbs > 0 ? (Math.abs(item.contribution) / maxAbs) * 50 + "%" : "0%";
    track.appendChild(bar);

    row.appendChild(name);
    row.appendChild(number);
    row.appendChild(track);
    return row;
  }

  function renderFactors(rows) {
    var raisingRoot = document.getElementById("raising-factors");
    var loweringRoot = document.getElementById("lowering-factors");
    raisingRoot.textContent = "";
    loweringRoot.textContent = "";
    var raising = rows
      .filter(function (item) { return item.contribution > 0; })
      .sort(function (a, b) { return b.contribution - a.contribution; })
      .slice(0, 5);
    var lowering = rows
      .filter(function (item) { return item.contribution < 0; })
      .sort(function (a, b) { return a.contribution - b.contribution; })
      .slice(0, 5);
    var maxAbs = Math.max(
      0.0001,
      raising.concat(lowering).reduce(function (best, item) {
        return Math.max(best, Math.abs(item.contribution));
      }, 0)
    );
    if (!raising.length) {
      var none = document.createElement("p");
      none.className = "result-note";
      none.textContent = "No input raises the output above its baseline.";
      raisingRoot.appendChild(none);
    } else {
      raising.forEach(function (item) { raisingRoot.appendChild(factorRow(item, maxAbs)); });
    }
    if (!lowering.length) {
      var noneLow = document.createElement("p");
      noneLow.className = "result-note";
      noneLow.textContent = "No input lowers the output below its baseline.";
      loweringRoot.appendChild(noneLow);
    } else {
      lowering.forEach(function (item) { loweringRoot.appendChild(factorRow(item, maxAbs)); });
    }
  }

  function renderDomains(rows) {
    var root = document.getElementById("domain-factors");
    root.textContent = "";
    var sums = {};
    DOMAINS.forEach(function (entry) { sums[entry[0]] = 0; });
    rows.forEach(function (item) {
      if (Object.prototype.hasOwnProperty.call(sums, item.domain)) {
        sums[item.domain] += item.contribution;
      }
    });
    var maxAbs = Math.max.apply(
      null,
      DOMAINS.map(function (entry) { return Math.abs(sums[entry[0]]); }).concat([0.0001])
    );
    DOMAINS.forEach(function (entry) {
      var row = document.createElement("div");
      row.className = "domain-row";
      var name = document.createElement("span");
      name.textContent = entry[1];
      var track = document.createElement("div");
      track.className = "domain-track";
      var bar = document.createElement("span");
      bar.className = "domain-bar " + (sums[entry[0]] >= 0 ? "positive" : "negative");
      bar.style.width = (Math.abs(sums[entry[0]]) / maxAbs) * 50 + "%";
      track.appendChild(bar);
      var number = document.createElement("span");
      number.className = "factor-number";
      number.textContent = sums[entry[0]].toFixed(3);
      row.appendChild(name);
      row.appendChild(track);
      row.appendChild(number);
      root.appendChild(row);
    });
  }

  function render() {
    var patient = readPatient();
    var errors = validate(patient);
    if (errors.length) {
      errorBox.hidden = false;
      errorBox.textContent = errors.join(" ");
      document.getElementById("risk-note").textContent = "No score: an input is outside the observed range.";
      return;
    }
    errorBox.hidden = true;
    errorBox.textContent = "";

    var raw = scoreApi.scoreRaw(params, patient);
    var risk = scoreApi.score(params, patient);
    var interval = scoreApi.interval(params, patient);
    var tier = tierFor(risk);
    var conformal = conformalFor(raw);
    var rows = scoreApi.contributions(params, patient);
    var imputed = rows.filter(function (item) { return item.imputed; });

    document.getElementById("risk-pct").textContent = (risk * 100).toFixed(1);
    document.getElementById("raw-pct").textContent = (raw * 100).toFixed(1) + "%";
    document.getElementById("model-name").textContent =
      params.model + " · " + params.n_train + " patients";
    document.getElementById("risk-note").textContent =
      "Calibrated on cross-fitted out-of-fold risks. Raw model probability " +
      (raw * 100).toFixed(1) + "%.";

    var chip = document.getElementById("tier-chip");
    chip.textContent = tier;
    chip.className = "tier-chip tier-" + tier.toLowerCase();

    document.getElementById("interval-low").textContent = (interval[0] * 100).toFixed(1) + "%";
    document.getElementById("interval-high").textContent = (interval[1] * 100).toFixed(1) + "%";
    var fill = document.getElementById("interval-fill");
    fill.style.left = interval[0] * 100 + "%";
    fill.style.width = Math.max(0, interval[1] - interval[0]) * 100 + "%";

    var setText = {
      CAD: "CAD only",
      Normal: "Normal only",
      both: "Both classes (uncertain)",
      empty: "Neither class (uncertain)",
    }[conformal.label];
    var setCell = document.getElementById("conformal-set");
    setCell.textContent = setText;
    setCell.title = conformal.uncertain
      ? "The 90% conformal set contains both classes; the model is uncertain for this patient."
      : "The 90% conformal set contains one class.";

    var imputedCell = document.getElementById("imputed-count");
    if (!imputed.length) {
      imputedCell.textContent = "0";
    } else {
      imputedCell.textContent =
        imputed.length + " (" + imputed.map(function (item) { return displayLabel(item.feature); }).join(", ") + ")";
    }

    renderFactors(rows);
    renderDomains(rows);

    var tiers = params.tiers;
    document.getElementById("tier-context").textContent =
      "Tier cutoffs come from the same 303 out-of-fold risks: Low n=" + tiers.low_n +
      " (" + (tiers.low_rate * 100).toFixed(0) + "% CAD), Moderate n=" + tiers.moderate_n +
      " (" + (tiers.moderate_rate * 100).toFixed(0) + "%), High n=" + tiers.high_n +
      " (" + (tiers.high_rate * 100).toFixed(0) + "%). The Low tier is tiny, so treat it as descriptive, not a guarantee.";
  }

  function scheduleRender() {
    if (pendingFrame !== null) {
      return;
    }
    pendingFrame = window.requestAnimationFrame(function () {
      pendingFrame = null;
      render();
    });
  }

  buildFields();
  resetMedians();

  document.querySelectorAll("[data-example]").forEach(function (button) {
    var index = Number(button.getAttribute("data-example"));
    if (!window.DEMO_PATIENTS || !window.DEMO_PATIENTS[index]) {
      button.hidden = true;
      return;
    }
    button.addEventListener("click", function () {
      applyPatient(window.DEMO_PATIENTS[index]);
    });
  });
  document.getElementById("reset-medians").addEventListener("click", resetMedians);
  form.addEventListener("submit", function (event) {
    event.preventDefault();
  });
})();
