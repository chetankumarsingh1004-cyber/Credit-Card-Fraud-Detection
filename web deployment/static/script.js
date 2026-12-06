(function () {
  "use strict";

  var form = document.getElementById("check-form");
  var resultEl = document.getElementById("result");
  var errorEl = document.getElementById("form-error");
  var submitBtn = document.getElementById("submit-btn");

  var PRESETS = {
    normal: {
      amount: 1800, avg_spending: 1500, hour: 14, txn_last_hour: 1,
      distance_km: 8, is_international: "0", merchant_category: "Grocery"
    },
    suspicious: {
      amount: 48000, avg_spending: 1500, hour: 2, txn_last_hour: 7,
      distance_km: 620, is_international: "1", merchant_category: "Electronics"
    }
  };

  function el(tag, className, text) {
    var node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function fillForm(values) {
    Object.keys(values).forEach(function (key) {
      var field = form.elements[key];
      if (field) field.value = values[key]; // works for inputs, select and radio groups
    });
  }

  function showError(message) {
    errorEl.textContent = message;
    errorEl.hidden = false;
  }

  function clearError() {
    errorEl.hidden = true;
    errorEl.textContent = "";
  }

  function readForm() {
    var data = {};
    ["amount", "avg_spending", "hour", "txn_last_hour", "distance_km", "merchant_category"].forEach(function (name) {
      data[name] = form.elements[name].value;
    });
    data.is_international = form.elements["is_international"].value;
    return data;
  }

  function pct(x) {
    var v = x * 100;
    return (v < 10 ? v.toFixed(1) : Math.round(v)) + "%";
  }

  function signed(n) {
    return (n > 0 ? "+" : "") + n.toFixed(2);
  }

  // One plain-English sentence naming the biggest drivers
  function summarize(result) {
    var toward = result.is_fraud ? "fraud" : "legitimate";
    var drivers = result.explanation
      .filter(function (item) { return item.direction === toward; })
      .slice(0, 2)
      .map(function (item) { return item.label + " (" + item.value + ")"; });
    if (!drivers.length) return "No single detail stands out.";
    var lead = result.is_fraud ? "Mainly pushed toward fraud by " : "Mainly pushed toward legitimate by ";
    return lead + drivers.join(" and ") + ".";
  }

  function renderResult(result) {
    resultEl.textContent = "";

    // verdict
    var verdict = el("div", "verdict" + (result.is_fraud ? " is-fraud" : ""));
    verdict.appendChild(el("div", "word", result.is_fraud ? "Fraud" : "Legitimate"));
    verdict.appendChild(el("p", "sub", result.is_fraud
      ? "This transaction looks fraudulent. Hold it or ask the customer to verify."
      : "This transaction looks like normal behavior. It can go through."));
    resultEl.appendChild(verdict);

    // probability meter
    var meter = el("div", "meter" + (result.is_fraud ? " is-fraud" : ""));
    var head = el("div", "meter-head");
    head.appendChild(el("span", null, "Fraud probability"));
    head.appendChild(el("strong", null, pct(result.probability)));
    meter.appendChild(head);

    var track = el("div", "meter-track");
    track.setAttribute("role", "img");
    track.setAttribute("aria-label", "Fraud probability " + pct(result.probability) +
      ", decision threshold " + pct(result.threshold));
    var fill = el("div", "meter-fill");
    var tick = el("div", "meter-tick");
    tick.style.left = "calc(" + (result.threshold * 100) + "% - 1px)";
    track.appendChild(fill);
    track.appendChild(tick);
    meter.appendChild(track);
    meter.appendChild(el("p", "meter-note",
      "The amber mark is the decision threshold (" + pct(result.threshold) +
      "). At or above it, the transaction is flagged as fraud."));
    resultEl.appendChild(meter);

    // SHAP explanation
    var why = el("div", "why");
    why.appendChild(el("h3", null, "Why this result"));
    why.appendChild(el("p", "summary", summarize(result)));

    var axis = el("div", "axis-head");
    axis.appendChild(el("span", "spacer", ""));
    var scale = el("span", "scale");
    scale.appendChild(el("span", null, "Toward legitimate"));
    scale.appendChild(el("span", null, "Toward fraud"));
    axis.appendChild(scale);
    why.appendChild(axis);

    var list = el("ul", "shap-list");
    var bars = [];
    result.explanation.forEach(function (item) {
      var row = el("li", "shap-row");

      var name = el("div", "shap-name", item.label);
      name.appendChild(el("small", null, item.value));
      row.appendChild(name);

      var track2 = el("div", "bar-track");
      var widthPct = Math.max(item.share * 46, 1.5); // each side is 50% wide; keep a little margin
      var bar = el("div", "bar " + item.direction);
      track2.appendChild(bar);
      var num = el("span", "bar-num " + item.direction, signed(item.shap));
      num.style.setProperty("--w", widthPct + "%");
      track2.appendChild(num);
      track2.setAttribute("aria-label", item.label + ": " +
        (item.direction === "fraud" ? "raises" : "lowers") + " fraud risk (" + signed(item.shap) + ")");
      row.appendChild(track2);
      list.appendChild(row);

      bars.push({ node: bar, width: widthPct });
    });
    why.appendChild(list);

    why.appendChild(el("p", "footnote",
      "Bars show SHAP values in log-odds. Right (red) raises the fraud score, left (green) lowers it. " +
      "A typical transaction starts at about " + pct(result.base_probability) + " fraud probability."));
    resultEl.appendChild(why);

    // animate after the elements are in the DOM
    requestAnimationFrame(function () {
      requestAnimationFrame(function () {
        fill.style.width = Math.max(result.probability * 100, 1.5) + "%";
        bars.forEach(function (b) { b.node.style.width = b.width + "%"; });
      });
    });
  }

  form.addEventListener("submit", function (event) {
    event.preventDefault();
    clearError();

    submitBtn.disabled = true;
    submitBtn.textContent = "Checking…";
    resultEl.textContent = "";
    resultEl.appendChild(el("p", "loading", "Checking the transaction…"));

    fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(readForm())
    })
      .then(function (res) {
        return res.json().then(function (body) { return { ok: res.ok, body: body }; });
      })
      .then(function (out) {
        if (!out.ok) {
          resultEl.textContent = "";
          resultEl.appendChild(el("p", "empty", "No result yet. Fix the highlighted problem and check again."));
          showError(out.body.error || "Something went wrong. Check the values and try again.");
          return;
        }
        renderResult(out.body);
      })
      .catch(function () {
        resultEl.textContent = "";
        resultEl.appendChild(el("p", "empty", "No result yet."));
        showError("Could not reach the server. Make sure main.py is running, then try again.");
      })
      .then(function () {
        submitBtn.disabled = false;
        submitBtn.textContent = "Check transaction";
      });
  });

  document.querySelectorAll("[data-preset]").forEach(function (btn) {
    btn.addEventListener("click", function () {
      fillForm(PRESETS[btn.getAttribute("data-preset")]);
      clearError();
    });
  });
})();
