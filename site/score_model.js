/* Pure-arithmetic scorer for the exported final LogReg parameters.
 *
 * Works as a classic browser script (window.CARP_SCORE) and in Node
 * (globalThis.CARP_SCORE).  No fetch, no modules, no dependencies.
 */
(function (global) {
  "use strict";

  function sigmoid(value) {
    if (value >= 0) {
      return 1 / (1 + Math.exp(-value));
    }
    var exponential = Math.exp(value);
    return exponential / (1 + exponential);
  }

  function isotonicPredict(x, xs, ys) {
    if (!xs || xs.length === 0) {
      return 0;
    }
    if (xs.length === 1) {
      return ys[0];
    }
    if (x <= xs[0]) {
      return ys[0];
    }
    if (x >= xs[xs.length - 1]) {
      return ys[ys.length - 1];
    }
    var low = 0;
    var high = xs.length - 1;
    while (high - low > 1) {
      var middle = Math.floor((low + high) / 2);
      if (xs[middle] <= x) {
        low = middle;
      } else {
        high = middle;
      }
    }
    var fraction = (x - xs[low]) / (xs[high] - xs[low]);
    return ys[low] + fraction * (ys[high] - ys[low]);
  }

  function numericValue(item, patient) {
    var value = patient[item.name];
    if (value === null || value === undefined || value === "" || Number.isNaN(Number(value))) {
      return item.median;
    }
    return Number(value);
  }

  function encode(params, patient) {
    var vector = [];
    var names = [];
    params.preprocessing.numeric.forEach(function (item) {
      var value = numericValue(item, patient);
      vector.push(item.scale ? (value - item.mean) / item.scale : 0);
      names.push(item.name);
    });
    params.preprocessing.categorical.forEach(function (item) {
      var raw = patient[item.name];
      var value = raw === null || raw === undefined ? item.mode : String(raw);
      var fixes = params.value_fixes && params.value_fixes[item.name];
      if (fixes && Object.prototype.hasOwnProperty.call(fixes, value)) {
        value = fixes[value];
      }
      item.categories.forEach(function (category) {
        vector.push(value === category ? 1 : 0);
        names.push(item.name + "_" + category);
      });
    });
    return { vector: vector, names: names };
  }

  function scoreRaw(params, patient) {
    var encoded = encode(params, patient);
    var logit = params.intercept;
    for (var index = 0; index < encoded.vector.length; index += 1) {
      var coefficient = params.coefficient_map[encoded.names[index]];
      if (coefficient !== undefined) {
        logit += coefficient * encoded.vector[index];
      }
    }
    return sigmoid(logit);
  }

  function score(params, patient) {
    var raw = scoreRaw(params, patient);
    return isotonicPredict(raw, params.isotonic.x, params.isotonic.y);
  }

  function interval(params, patient) {
    var encoded = encode(params, patient);
    var values = [];
    params.bootstrap.coefficients.forEach(function (vector) {
      var logit = vector[vector.length - 1];
      for (var index = 0; index < encoded.vector.length; index += 1) {
        logit += vector[index] * encoded.vector[index];
      }
      values.push(isotonicPredict(sigmoid(logit), params.isotonic.x, params.isotonic.y));
    });
    values.sort(function (a, b) {
      return a - b;
    });
    var lowIndex = Math.floor(0.025 * (values.length - 1));
    var highIndex = Math.ceil(0.975 * (values.length - 1));
    return [values[lowIndex], values[highIndex]];
  }

  function contributions(params, patient) {
    var baseline = {};
    params.encoded_features.forEach(function (item) {
      baseline[item.name] = item.baseline;
    });
    var rows = [];
    params.preprocessing.numeric.forEach(function (item) {
      var raw = patient[item.name];
      var missing = raw === null || raw === undefined || raw === "" ||
        Number.isNaN(Number(raw));
      var value = missing ? item.median : Number(raw);
      var scaled = item.scale ? (value - item.mean) / item.scale : 0;
      var coefficient = params.coefficient_map[item.name] || 0;
      rows.push({
        feature: item.name,
        label: (params.feature_labels && params.feature_labels[item.name]) || item.name,
        value: value,
        imputed: missing,
        contribution: coefficient * (scaled - (baseline[item.name] || 0)),
        domain: params.domain_by_feature[item.name] || "other",
      });
    });
    params.preprocessing.categorical.forEach(function (item) {
      var raw = patient[item.name];
      var missing = raw === null || raw === undefined;
      var value = missing ? item.mode : String(raw);
      var fixes = params.value_fixes && params.value_fixes[item.name];
      if (fixes && Object.prototype.hasOwnProperty.call(fixes, value)) {
        value = fixes[value];
      }
      var total = 0;
      item.categories.forEach(function (category) {
        var encoded = item.name + "_" + category;
        var indicator = value === category ? 1 : 0;
        var coefficient = params.coefficient_map[encoded] || 0;
        total += coefficient * (indicator - (baseline[encoded] || 0));
      });
      rows.push({
        feature: item.name,
        label: (params.feature_labels && params.feature_labels[item.name]) || item.name,
        value: value,
        imputed: missing,
        contribution: total,
        domain: params.domain_by_feature[item.name] || "other",
      });
    });
    return rows;
  }

  global.CARP_SCORE = {
    sigmoid: sigmoid,
    isotonic: isotonicPredict,
    encode: encode,
    scoreRaw: scoreRaw,
    score: score,
    interval: interval,
    contributions: contributions,
  };
})(typeof window !== "undefined" ? window : globalThis);
