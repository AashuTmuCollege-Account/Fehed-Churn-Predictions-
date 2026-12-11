/* Customer Churn Intelligence — Interactive Frontend Controller */

const state = {
  report: null,
  eda: null,
  staticMode: false,
  staticModel: null,
  staticWatchlist: null,
  activeModel: "logistic_regression",
  inspectedModel: "logistic_regression",
  threshold: 0.5,
  watchlistRisk: "All",
  watchlistSearch: "",
  batchCsvContent: "",
};

const PRESETS = {
  high_risk: {
    customerID: "7590-VHVEG",
    Contract: "Month-to-month",
    tenure: 4,
    MonthlyCharges: 89.5,
    InternetService: "Fiber optic",
    PaymentMethod: "Electronic check",
    OnlineSecurity: "No",
    TechSupport: "No",
    OnlineBackup: "No",
    DeviceProtection: "No",
    StreamingTV: "Yes",
    StreamingMovies: "Yes",
    PaperlessBilling: "Yes",
    SeniorCitizen: "0",
    Partner: "No",
    Dependents: "No",
    PhoneService: "Yes",
    MultipleLines: "No",
  },
  new_signup: {
    customerID: "9237-HQITU",
    Contract: "Month-to-month",
    tenure: 1,
    MonthlyCharges: 70.5,
    InternetService: "Fiber optic",
    PaymentMethod: "Electronic check",
    OnlineSecurity: "No",
    TechSupport: "No",
    OnlineBackup: "No",
    DeviceProtection: "No",
    StreamingTV: "No",
    StreamingMovies: "No",
    PaperlessBilling: "Yes",
    SeniorCitizen: "0",
    Partner: "No",
    Dependents: "No",
    PhoneService: "Yes",
    MultipleLines: "No",
  },
  loyal_annual: {
    customerID: "4482-KLMNP",
    Contract: "Two year",
    tenure: 64,
    MonthlyCharges: 62.0,
    InternetService: "DSL",
    PaymentMethod: "Bank transfer (automatic)",
    OnlineSecurity: "Yes",
    TechSupport: "Yes",
    OnlineBackup: "Yes",
    DeviceProtection: "Yes",
    StreamingTV: "No",
    StreamingMovies: "No",
    PaperlessBilling: "No",
    SeniorCitizen: "0",
    Partner: "Yes",
    Dependents: "Yes",
    PhoneService: "Yes",
    MultipleLines: "Yes",
  },
  senior_check: {
    customerID: "3810-SNRCK",
    Contract: "Month-to-month",
    tenure: 11,
    MonthlyCharges: 95.0,
    InternetService: "Fiber optic",
    PaymentMethod: "Electronic check",
    OnlineSecurity: "No",
    TechSupport: "No",
    OnlineBackup: "Yes",
    DeviceProtection: "No",
    StreamingTV: "Yes",
    StreamingMovies: "Yes",
    PaperlessBilling: "Yes",
    SeniorCitizen: "1",
    Partner: "No",
    Dependents: "No",
    PhoneService: "Yes",
    MultipleLines: "Yes",
  },
};

const MODEL_COLORS = {
  logistic_regression: "var(--accent)",
  decision_tree: "var(--ink-tertiary)",
  random_forest: "var(--safe)",
  gradient_boosting: "var(--ink-primary)",
};

const SUN_ICON = `<svg width="13" height="13" viewBox="0 0 16 16" fill="none"><circle cx="8" cy="8" r="3.2" stroke="currentColor" stroke-width="1.5"/><path d="M8 1.4v1.5M8 13.1v1.5M1.4 8h1.5M13.1 8h1.5M3.3 3.3l1.1 1.1M11.6 11.6l1.1 1.1M12.7 3.3l-1.1 1.1M4.4 11.6l-1.1 1.1" stroke="currentColor" stroke-width="1.4" stroke-linecap="round"/></svg>`;
const MOON_ICON = `<svg width="13" height="13" viewBox="0 0 16 16" fill="none"><path d="M13.5 10.2A5.8 5.8 0 0 1 5.8 2.5a6 6 0 1 0 7.7 7.7Z" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"/></svg>`;

function applyTheme(theme) {
  const isDark = theme === "dark";
  document.documentElement.setAttribute("data-theme", isDark ? "dark" : "light");
  const label = $("theme-label");
  const icon = $("theme-icon");
  if (label) label.textContent = isDark ? "Light" : "Dark";
  if (icon) icon.innerHTML = isDark ? SUN_ICON : MOON_ICON;
}

function initTheme() {
  const saved = localStorage.getItem("churn_theme");
  const prefersDark =
    window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
  applyTheme(saved || (prefersDark ? "dark" : "light"));
}

function $(id) {
  return document.getElementById(id);
}

function showToast(msg) {
  const el = $("toast");
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => el.classList.remove("show"), 2800);
}

function formatMoney(val) {
  return `₹${Number(val || 0).toLocaleString("en-IN", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  })}`;
}

function tierClass(tier) {
  const t = String(tier || "").toLowerCase();
  if (t === "critical") return "tier-critical";
  if (t === "high") return "tier-high";
  if (t === "moderate") return "tier-moderate";
  return "tier-low";
}

function riskStrokeColor(probPct) {
  if (probPct >= 50) return "var(--danger)";
  if (probPct >= 30) return "var(--warn)";
  return "var(--safe)";
}

async function fetchJSON(url, opts = {}) {
  const res = await fetch(url, opts);
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.error || `HTTP ${res.status}`);
  }
  return data;
}

/* ---------- Static GitHub Pages Inference & Storage ---------- */

function classifyRiskTierJS(prob) {
  if (prob >= 0.7) return "Critical";
  if (prob >= 0.5) return "High";
  if (prob >= 0.3) return "Moderate";
  return "Low";
}

function predictProbJS(customer) {
  const m = state.staticModel;
  let z = m.intercept;
  let idx = 0;

  m.numeric_features.forEach((col, i) => {
    let val = Number(customer[col]);
    if (Number.isNaN(val)) val = m.numeric_medians[i];
    const scaled = (val - m.numeric_means[i]) / (m.numeric_scales[i] || 1);
    z += m.coef[idx] * scaled;
    idx += 1;
  });

  m.categorical_features.forEach((col, i) => {
    const rawVal = String(customer[col] ?? m.categorical_defaults[i]);
    const cats = m.categorical_categories[i];
    cats.forEach((cat) => {
      if (rawVal === cat) z += m.coef[idx];
      idx += 1;
    });
  });

  return 1 / (1 + Math.exp(-z));
}

function predictCustomerJS(customer) {
  const m = state.staticModel;
  const prob = predictProbJS(customer);
  const pred = prob >= 0.5 ? 1 : 0;
  const monthly = Number(customer.MonthlyCharges || 0);
  const baseline = m.neutral_baseline;

  const drivers = [];
  m.all_features.forEach((col) => {
    if (String(customer[col]) === String(baseline[col])) return;
    const perturbed = { ...customer, [col]: baseline[col] };
    if (col === "tenure") {
      perturbed.TotalCharges = Number(baseline.tenure) * monthly;
    }
    const deltaPct = Number(((prob - predictProbJS(perturbed)) * 100).toFixed(1));
    if (Math.abs(deltaPct) >= 0.3) {
      let valDisplay = customer[col];
      if (col === "SeniorCitizen") valDisplay = Number(valDisplay) === 1 ? "Yes" : "No";
      else if (col === "MonthlyCharges" || col === "TotalCharges") valDisplay = formatMoney(valDisplay);
      else if (col === "tenure") valDisplay = `${Number(valDisplay)} months`;

      drivers.push({
        feature: m.readable_names[col] || col,
        value: String(valDisplay),
        impact_pct: deltaPct,
        direction: deltaPct > 0 ? "increases_risk" : "reduces_risk",
      });
    }
  });
  drivers.sort((a, b) => Math.abs(b.impact_pct) - Math.abs(a.impact_pct));

  const s1Monthly = Number((monthly * 0.88).toFixed(2));
  const p1 = predictProbJS({ ...customer, Contract: "One year", MonthlyCharges: s1Monthly });

  const s2 = { ...customer };
  if (s2.InternetService !== "No") {
    s2.TechSupport = "Yes";
    s2.OnlineSecurity = "Yes";
  }
  const p2 = predictProbJS(s2);

  const s3Monthly = Number(Math.max(18, monthly - 5).toFixed(2));
  const p3 = predictProbJS({
    ...customer,
    PaymentMethod: "Bank transfer (automatic)",
    MonthlyCharges: s3Monthly,
  });

  return {
    customer_id: String(customer.customerID || "NEW-ACCOUNT").trim() || "NEW-ACCOUNT",
    model_used: "logistic_regression",
    model_label: "Logistic Regression (Live Browser Engine)",
    churn_probability: Number((prob * 100).toFixed(2)),
    predicted_churn: pred,
    predicted_label: pred === 1 ? "Likely to Churn" : "Not Likely to Churn",
    risk_tier: classifyRiskTierJS(prob),
    monthly_charges: Number(monthly.toFixed(2)),
    annual_revenue_at_risk: Number((monthly * 12 * prob).toFixed(2)),
    drivers: drivers.slice(0, 6),
    retention_offers: [
      {
        id: "annual_discount",
        title: "One-Year Contract + 12% Loyalty Credit",
        description: "Locks annual term and reduces monthly bill by 12%.",
        new_probability: Number((p1 * 100).toFixed(1)),
        risk_reduction_pct: Number(((prob - p1) * 100).toFixed(1)),
      },
      {
        id: "care_bundle",
        title: "Complimentary Security & Priority Tech Support",
        description: "Waives add-on fees for 6 months to deepen product stickiness.",
        new_probability: Number((p2 * 100).toFixed(1)),
        risk_reduction_pct: Number(((prob - p2) * 100).toFixed(1)),
      },
      {
        id: "autopay_credit",
        title: "Auto-Pay Enrollment + ₹5 Monthly Rebate",
        description: "Shifts from manual check payment to frictionless bank autopay.",
        new_probability: Number((p3 * 100).toFixed(1)),
        risk_reduction_pct: Number(((prob - p3) * 100).toFixed(1)),
      },
    ],
  };
}

function getStaticWatchlistAccounts() {
  const saved = localStorage.getItem("churn_static_watchlist");
  if (saved) {
    try {
      return JSON.parse(saved);
    } catch {
      /* ignore parse error */
    }
  }
  return state.staticWatchlist ? [...state.staticWatchlist.accounts] : [];
}

function computeStaticWatchlistPayload(riskFilter, search) {
  const all = getStaticWatchlistAccounts();
  const q = String(search || "").trim().toLowerCase();
  const filtered = all
    .filter((acc) => riskFilter === "All" || acc.risk_tier === riskFilter)
    .filter(
      (acc) =>
        !q ||
        acc.customer_id.toLowerCase().includes(q) ||
        acc.contract.toLowerCase().includes(q) ||
        acc.internet_service.toLowerCase().includes(q)
    )
    .sort((a, b) => b.churn_probability - a.churn_probability);

  let mrrAtRisk = 0;
  let mrrSaved = 0;
  let accountsSaved = 0;
  let openAlerts = 0;
  all.forEach((a) => {
    if ((a.risk_tier === "Critical" || a.risk_tier === "High") && a.retention_status !== "Retained") {
      mrrAtRisk += Number(a.monthly_charges || 0);
    }
    if (a.retention_status === "Retained") {
      mrrSaved += Number(a.monthly_charges || 0);
      accountsSaved += 1;
    }
    if (a.retention_status === "Open" && Number(a.predicted_churn) === 1) {
      openAlerts += 1;
    }
  });

  return {
    accounts: filtered,
    summary: {
      total_accounts: all.length,
      mrr_at_risk: Number(mrrAtRisk.toFixed(2)),
      mrr_saved: Number(mrrSaved.toFixed(2)),
      accounts_saved: accountsSaved,
      open_alerts: openAlerts,
    },
  };
}

function parseCSVText(text) {
  const lines = text.trim().split(/\r?\n/).filter(Boolean);
  if (lines.length < 2) return [];
  const headers = lines[0].split(",").map((h) => h.trim());
  return lines.slice(1).map((line) => {
    const vals = line.split(",");
    const row = {};
    headers.forEach((h, i) => {
      row[h] = (vals[i] || "").trim();
    });
    return row;
  });
}

/* ---------- Bootstrapping & Overview ---------- */

async function loadOverview() {
  let data;
  try {
    data = await fetchJSON("/api/overview");
    state.staticMode = false;
  } catch {
    state.staticMode = true;
    const [ov, wl, inf] = await Promise.all([
      fetchJSON("./data/overview.json"),
      fetchJSON("./data/watchlist.json"),
      fetchJSON("./data/inference_model.json"),
    ]);
    data = ov;
    state.staticWatchlist = wl;
    state.staticModel = inf;
  }

  state.report = data.report;
  state.eda = data.eda;

  const bestKey = data.report.best_model;
  state.activeModel = state.staticMode ? "logistic_regression" : bestKey;
  state.inspectedModel = bestKey;

  renderHero(data);
  renderEDA(data.eda, data.report.audit);
  renderModelsSection();
  syncModelSegmented();

  await Promise.all([runPrediction(false), loadWatchlist()]);
}

function renderHero(data) {
  const { report, eda, watchlist_summary: wl } = data;
  const ov = eda.overview;
  const audit = report.audit;
  const best = report.models[report.best_model];

  $("nav-active-model").textContent = `${best.label} (${(best.roc_auc * 100).toFixed(1)}% AUC)`;
  $("kpi-total-records").textContent = ov.total_customers.toLocaleString("en-US");
  $("kpi-cleaning-note").textContent = `${audit.duplicates_removed} duplicates removed, ${audit.missing_values_detected} blanks imputed`;
  $("kpi-churn-rate").textContent = `${ov.churn_rate_pct}%`;
  $("kpi-churn-counts").textContent = `${ov.churned_customers.toLocaleString("en-US")} churned of ${ov.total_customers.toLocaleString("en-US")}`;
  $("kpi-best-auc").textContent = best.roc_auc.toFixed(3);
  $("kpi-best-model").textContent = `${best.label} (F1 ${best.f1_score.toFixed(3)})`;
  $("kpi-mrr-risk").textContent = formatMoney(wl.mrr_at_risk);
  $("kpi-open-alerts").textContent = `${wl.open_alerts} open high-risk alerts`;
}

/* ---------- Single Customer Predictor ---------- */

function syncModelSegmented() {
  document.querySelectorAll("#model-segmented button").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.model === state.activeModel);
  });
}

function applyPreset(presetKey) {
  const p = PRESETS[presetKey];
  if (!p) return;
  $("f-customer-id").value = p.customerID;
  $("f-contract").value = p.Contract;
  $("f-tenure").value = p.tenure;
  $("f-monthly").value = p.MonthlyCharges;
  $("f-internet").value = p.InternetService;
  $("f-payment").value = p.PaymentMethod;
  $("f-security").value = p.OnlineSecurity;
  $("f-support").value = p.TechSupport;
  $("f-backup").value = p.OnlineBackup;
  $("f-protection").value = p.DeviceProtection;
  $("f-tv").value = p.StreamingTV;
  $("f-movies").value = p.StreamingMovies;
  $("f-paperless").value = p.PaperlessBilling;
  $("f-senior").value = p.SeniorCitizen;
  $("f-partner").value = p.Partner;
  $("f-dependents").value = p.Dependents;
  $("f-phone").value = p.PhoneService;
  $("f-lines").value = p.MultipleLines;
  updateSliderLabels();
}

function updateSliderLabels() {
  const tenure = Number($("f-tenure").value);
  const monthly = Number($("f-monthly").value);
  $("lbl-tenure").textContent = `${tenure} month${tenure === 1 ? "" : "s"}`;
  $("lbl-monthly").textContent = formatMoney(monthly);
}

function collectCustomerPayload() {
  const tenure = Number($("f-tenure").value);
  const monthly = Number($("f-monthly").value);
  return {
    customerID: $("f-customer-id").value.trim() || "NEW-ACCOUNT",
    Contract: $("f-contract").value,
    tenure,
    MonthlyCharges: monthly,
    TotalCharges: Number((tenure * monthly).toFixed(2)),
    InternetService: $("f-internet").value,
    PaymentMethod: $("f-payment").value,
    OnlineSecurity: $("f-security").value,
    TechSupport: $("f-support").value,
    OnlineBackup: $("f-backup").value,
    DeviceProtection: $("f-protection").value,
    StreamingTV: $("f-tv").value,
    StreamingMovies: $("f-movies").value,
    PaperlessBilling: $("f-paperless").value,
    SeniorCitizen: Number($("f-senior").value),
    Partner: $("f-partner").value,
    Dependents: $("f-dependents").value,
    PhoneService: $("f-phone").value,
    MultipleLines: $("f-lines").value,
  };
}

async function runPrediction(saveToWatchlist = true) {
  const btn = $("btn-run-predict");
  btn.disabled = true;
  btn.textContent = "Scoring...";
  try {
    const customer = collectCustomerPayload();
    const shouldSave = saveToWatchlist && $("f-save-watchlist").checked;
    let res;
    if (state.staticMode) {
      res = predictCustomerJS(customer);
      if (shouldSave) {
        const list = getStaticWatchlistAccounts();
        const existingIdx = list.findIndex((a) => a.customer_id === res.customer_id);
        const record = {
          customer_id: res.customer_id,
          contract: customer.Contract,
          internet_service: customer.InternetService,
          payment_method: customer.PaymentMethod,
          tenure: customer.tenure,
          monthly_charges: res.monthly_charges,
          churn_probability: res.churn_probability,
          predicted_churn: res.predicted_churn,
          risk_tier: res.risk_tier,
          retention_status: res.predicted_churn === 1 ? "Open" : "Monitoring",
          retention_action: "",
        };
        if (existingIdx >= 0) list[existingIdx] = { ...list[existingIdx], ...record };
        else list.unshift(record);
        localStorage.setItem("churn_static_watchlist", JSON.stringify(list));
      }
    } else {
      res = await fetchJSON("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model_key: state.activeModel,
          save_to_watchlist: shouldSave,
          customer,
        }),
      });
    }
    renderPredictionOutput(res);
    if (shouldSave) {
      await loadWatchlist();
      showToast(
        state.staticMode
          ? `Saved ${res.customer_id} (${res.churn_probability}% risk) in browser`
          : `Saved ${res.customer_id} (${res.churn_probability}% risk) to SQLite`
      );
    }
  } catch (err) {
    showToast(err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "Run Churn Prediction";
  }
}

function renderPredictionOutput(res) {
  const prob = res.churn_probability;
  const circumference = 2 * Math.PI * 54;
  const offset = circumference * (1 - prob / 100);
  const arc = $("gauge-arc");
  arc.style.strokeDashoffset = offset.toFixed(2);
  arc.style.stroke = riskStrokeColor(prob);

  $("res-prob").textContent = `${prob.toFixed(1)}%`;
  const tierEl = $("res-tier");
  tierEl.textContent = `${res.risk_tier} Risk`;
  tierEl.className = `tier-pill ${tierClass(res.risk_tier)}`;
  $("res-verdict").textContent = res.predicted_label;
  $("res-meta").textContent = `${res.model_label} · ${formatMoney(res.annual_revenue_at_risk)}/yr expected revenue at risk`;

  const driversEl = $("res-drivers");
  if (!res.drivers || res.drivers.length === 0) {
    driversEl.innerHTML = `<div style="font-size:13px;color:var(--ink-secondary);">Customer matches baseline profile closely.</div>`;
  } else {
    const maxAbs = Math.max(...res.drivers.map((d) => Math.abs(d.impact_pct)), 5);
    driversEl.innerHTML = res.drivers
      .map((d) => {
        const isRisk = d.impact_pct > 0;
        const color = isRisk ? "var(--danger)" : "var(--safe)";
        const width = Math.min(100, (Math.abs(d.impact_pct) / maxAbs) * 100).toFixed(1);
        const sign = d.impact_pct > 0 ? "+" : "";
        return `
          <div class="driver-item">
            <div>
              <strong>${d.feature}</strong>
              <span style="color:var(--ink-secondary);"> · ${d.value}</span>
            </div>
            <span class="tabular" style="font-weight:600;color:${color};">
              ${sign}${d.impact_pct.toFixed(1)}%
            </span>
            <div class="driver-bar-track">
              <div class="driver-bar-fill" style="width:${width}%;background:${color};"></div>
            </div>
          </div>
        `;
      })
      .join("");
  }

  const offersEl = $("res-offers");
  offersEl.innerHTML = res.retention_offers
    .map(
      (o) => `
      <div class="offer-card">
        <div>
          <div class="offer-title">${o.title}</div>
          <div class="offer-desc">${o.description}</div>
        </div>
        <div class="offer-impact">
          <div class="offer-new-prob tabular">${o.new_probability.toFixed(1)}%</div>
          <div class="offer-delta tabular">${o.risk_reduction_pct >= 0 ? "-" : "+"}${Math.abs(o.risk_reduction_pct).toFixed(1)} pts</div>
        </div>
      </div>
    `
    )
    .join("");
}

/* ---------- Exploratory Data Analysis (Clean Apple Vector SVGs) ---------- */

function renderEDA(eda, audit) {
  renderContractChart(eda.by_contract);
  renderTenureChart(eda.by_tenure);
  renderChargesChart(eda.monthly_charges_hist);
  renderSegmentChart(eda.by_payment, eda.by_internet);

  $("audit-raw").textContent = audit.raw_rows.toLocaleString("en-US");
  $("audit-dups").textContent = `${audit.duplicates_removed} rows`;
  $("audit-missing").textContent = `${audit.missing_values_detected} cells`;
  $("audit-split").textContent = `${audit.train_rows.toLocaleString("en-US")} / ${audit.test_rows.toLocaleString("en-US")}`;
}

function renderContractChart(rows) {
  const maxRate = Math.max(...rows.map((r) => r.churn_rate), 50);
  const bars = rows
    .map((r, i) => {
      const y = 26 + i * 52;
      const w = (r.churn_rate / maxRate) * 260;
      const color =
        r.churn_rate > 30 ? "var(--danger)" : r.churn_rate > 15 ? "var(--accent)" : "var(--safe)";
      return `
        <text x="0" y="${y + 13}" font-size="12" fill="var(--ink-primary)" font-weight="500">${r.label}</text>
        <rect x="130" y="${y}" width="260" height="18" rx="9" fill="var(--chart-track)" />
        <rect x="130" y="${y}" width="${w.toFixed(1)}" height="18" rx="9" fill="${color}" />
        <text x="402" y="${y + 13}" font-size="12" fill="var(--ink-primary)" font-weight="600" class="tabular">${r.churn_rate}%</text>
        <text x="130" y="${y + 32}" font-size="11" fill="var(--ink-secondary)">${r.churned.toLocaleString()} churned of ${r.total.toLocaleString()}</text>
      `;
    })
    .join("");
  $("chart-contract").innerHTML = `<svg viewBox="0 0 460 190" width="100%" height="190">${bars}</svg>`;
}

function renderTenureChart(rows) {
  const w = 460;
  const h = 195;
  const padL = 42;
  const padR = 24;
  const padT = 22;
  const padB = 34;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const maxY = Math.max(...rows.map((r) => r.churn_rate), 50);

  const pts = rows.map((r, i) => {
    const x = padL + (i / Math.max(rows.length - 1, 1)) * plotW;
    const y = padT + plotH - (r.churn_rate / maxY) * plotH;
    return { x, y, r };
  });

  const polyline = pts.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");
  const area = `${padL},${padT + plotH} ${polyline} ${pts[pts.length - 1].x.toFixed(1)},${padT + plotH}`;

  const grid = [0, 25, 50]
    .map((tick) => {
      const gy = padT + plotH - (tick / maxY) * plotH;
      return `
        <line x1="${padL}" y1="${gy}" x2="${w - padR}" y2="${gy}" stroke="var(--chart-grid)" stroke-width="1" />
        <text x="${padL - 8}" y="${gy + 4}" text-anchor="end" font-size="10" fill="var(--ink-tertiary)">${tick}%</text>
      `;
    })
    .join("");

  const nodes = pts
    .map(
      (p) => `
      <circle cx="${p.x}" cy="${p.y}" r="4.5" fill="var(--accent)" stroke="var(--bg-primary)" stroke-width="2" />
      <text x="${p.x}" y="${p.y - 10}" text-anchor="middle" font-size="11" font-weight="600" fill="var(--ink-primary)">${p.r.churn_rate}%</text>
      <text x="${p.x}" y="${h - 10}" text-anchor="middle" font-size="11" fill="var(--ink-secondary)">${p.r.label}</text>
    `
    )
    .join("");

  $("chart-tenure").innerHTML = `
    <svg viewBox="0 0 ${w} ${h}" width="100%" height="${h}">
      ${grid}
      <polygon points="${area}" fill="var(--accent-soft)" />
      <polyline points="${polyline}" fill="none" stroke="var(--accent)" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" />
      ${nodes}
    </svg>
  `;
}

function renderChargesChart(bins) {
  const w = 460;
  const h = 195;
  const padL = 36;
  const padB = 34;
  const plotH = h - padB - 20;
  const maxVal = Math.max(...bins.flatMap((b) => [b.retained, b.churned]), 10);
  const groupW = (w - padL - 12) / bins.length;

  const bars = bins
    .map((b, i) => {
      const gx = padL + i * groupW + 6;
      const bw = (groupW - 14) / 2;
      const hRet = (b.retained / maxVal) * plotH;
      const hChu = (b.churned / maxVal) * plotH;
      const yRet = 20 + plotH - hRet;
      const yChu = 20 + plotH - hChu;
      return `
        <rect x="${gx}" y="${yRet.toFixed(1)}" width="${bw.toFixed(1)}" height="${hRet.toFixed(1)}" rx="3" fill="var(--chart-muted-bar)" />
        <rect x="${(gx + bw + 2).toFixed(1)}" y="${yChu.toFixed(1)}" width="${bw.toFixed(1)}" height="${hChu.toFixed(1)}" rx="3" fill="var(--accent)" />
        <text x="${(gx + bw).toFixed(1)}" y="${h - 10}" text-anchor="middle" font-size="9.5" fill="var(--ink-secondary)">${b.range}</text>
      `;
    })
    .join("");

  $("chart-charges").innerHTML = `
    <svg viewBox="0 0 ${w} ${h}" width="100%" height="${h}">
      <rect x="${w - 155}" y="4" width="10" height="10" rx="2" fill="var(--chart-muted-bar)" />
      <text x="${w - 140}" y="13" font-size="11" fill="var(--ink-secondary)">Retained</text>
      <rect x="${w - 75}" y="4" width="10" height="10" rx="2" fill="var(--accent)" />
      <text x="${w - 60}" y="13" font-size="11" fill="var(--ink-secondary)">Churned</text>
      ${bars}
    </svg>
  `;
}

function renderSegmentChart(paymentRows, internetRows) {
  const combined = [
    ...paymentRows.slice(0, 3).map((r) => ({ label: r.label.replace(" (automatic)", " (Auto)"), rate: r.churn_rate })),
    ...internetRows.map((r) => ({ label: `Internet: ${r.label}`, rate: r.churn_rate })),
  ];
  const maxRate = Math.max(...combined.map((c) => c.rate), 50);
  const rowsHtml = combined
    .map((item, idx) => {
      const y = 14 + idx * 30;
      const w = (item.rate / maxRate) * 200;
      const color = item.rate > 35 ? "var(--danger)" : "var(--accent)";
      return `
        <text x="0" y="${y + 12}" font-size="11.5" fill="var(--ink-primary)">${item.label}</text>
        <rect x="195" y="${y + 2}" width="200" height="10" rx="5" fill="var(--chart-track)" />
        <rect x="195" y="${y + 2}" width="${w.toFixed(1)}" height="10" rx="5" fill="${color}" />
        <text x="405" y="${y + 12}" font-size="11.5" font-weight="600" fill="var(--ink-primary)">${item.rate}%</text>
      `;
    })
    .join("");
  $("chart-segments").innerHTML = `<svg viewBox="0 0 460 198" width="100%" height="198">${rowsHtml}</svg>`;
}

/* ---------- Models & Diagnostics ---------- */

function renderModelsSection() {
  const report = state.report;
  const tbody = $("models-tbody");
  const keys = Object.keys(report.models);

  tbody.innerHTML = keys
    .map((key) => {
      const m = report.models[key];
      const isBest = key === report.best_model;
      const isSelected = key === state.inspectedModel;
      return `
        <tr data-model="${key}" class="${isSelected ? "selected-row" : ""}" style="cursor:pointer;">
          <td>
            <strong>${m.label}</strong>
            ${isBest ? `<span class="badge-optimal">Optimal</span>` : ""}
          </td>
          <td style="color:var(--ink-secondary);font-size:13px;">${m.role}</td>
          <td class="tabular">${(m.accuracy * 100).toFixed(2)}%</td>
          <td class="tabular">${(m.precision * 100).toFixed(2)}%</td>
          <td class="tabular">${(m.recall * 100).toFixed(2)}%</td>
          <td class="tabular"><strong>${m.f1_score.toFixed(4)}</strong></td>
          <td class="tabular">${m.roc_auc.toFixed(4)}</td>
          <td class="tabular">${m.cv_f1_mean.toFixed(4)} ± ${m.cv_f1_std.toFixed(3)}</td>
        </tr>
      `;
    })
    .join("");

  tbody.querySelectorAll("tr").forEach((tr) => {
    tr.addEventListener("click", () => {
      state.inspectedModel = tr.dataset.model;
      renderModelsSection();
    });
  });

  renderModelDiagnostics();
  renderRocCurves();
}

function renderModelDiagnostics() {
  const m = state.report.models[state.inspectedModel];
  $("cm-title").textContent = `${m.label} — Confusion Matrix & Threshold`;

  // Find closest threshold row
  const sweep = m.threshold_sweep || [];
  let row = sweep.find((s) => Math.abs(s.threshold - state.threshold) < 0.01);
  if (!row) {
    row = {
      threshold: 0.5,
      accuracy: m.accuracy,
      precision: m.precision,
      recall: m.recall,
      f1: m.f1_score,
      ...m.confusion_matrix,
    };
  }

  $("lbl-threshold").textContent = state.threshold.toFixed(2);
  $("threshold-metrics").textContent = `Accuracy ${(row.accuracy * 100).toFixed(1)}% · Precision ${(row.precision * 100).toFixed(1)}% · Recall ${(row.recall * 100).toFixed(1)}% · F1 ${row.f1.toFixed(3)}`;

  $("cm-grid").innerHTML = `
    <div class="cm-cell cm-good">
      <span>True Negatives (Retained Correctly)</span>
      <strong class="tabular">${row.tn.toLocaleString()}</strong>
      <small>No unnecessary incentive cost</small>
    </div>
    <div class="cm-cell cm-bad">
      <span>False Positives (False Alerts)</span>
      <strong class="tabular">${row.fp.toLocaleString()}</strong>
      <small>Flagged as churn but stayed</small>
    </div>
    <div class="cm-cell cm-bad">
      <span>False Negatives (Missed Churners)</span>
      <strong class="tabular">${row.fn.toLocaleString()}</strong>
      <small>Churned without intervention</small>
    </div>
    <div class="cm-cell cm-good">
      <span>True Positives (Caught Churners)</span>
      <strong class="tabular">${row.tp.toLocaleString()}</strong>
      <small>Correctly flagged for retention</small>
    </div>
  `;

  // Global feature importance
  $("global-imp-title").textContent = `${m.label} — Top Global Drivers`;
  const imps = m.feature_importance || [];
  const maxImp = Math.max(...imps.map((i) => i.importance_pct), 1);
  $("global-importance-list").innerHTML = imps
    .slice(0, 6)
    .map(
      (item) => `
      <div class="driver-item">
        <span>${item.feature}</span>
        <span class="tabular" style="font-weight:600;">${item.importance_pct.toFixed(1)}%</span>
        <div class="driver-bar-track">
          <div class="driver-bar-fill" style="width:${((item.importance_pct / maxImp) * 100).toFixed(1)}%;background:var(--accent);"></div>
        </div>
      </div>
    `
    )
    .join("");
}

function renderRocCurves() {
  const w = 440;
  const h = 210;
  const pad = 34;
  const plotW = w - pad * 2;
  const plotH = h - pad - 20;

  const paths = Object.entries(state.report.models)
    .map(([key, m]) => {
      const pts = m.roc_curve
        .map((p) => {
          const x = pad + p.fpr * plotW;
          const y = 14 + plotH - p.tpr * plotH;
          return `${x.toFixed(1)},${y.toFixed(1)}`;
        })
        .join(" ");
      const stroke = MODEL_COLORS[key] || "var(--accent)";
      const sw = key === state.inspectedModel ? 2.8 : 1.5;
      const op = key === state.inspectedModel ? 1 : 0.45;
      return `<polyline points="${pts}" fill="none" stroke="${stroke}" stroke-width="${sw}" opacity="${op}" />`;
    })
    .join("");

  const legend = Object.entries(state.report.models)
    .map(([key, m], idx) => {
      const lx = pad + idx * 100;
      return `
        <rect x="${lx}" y="${h - 14}" width="8" height="8" rx="2" fill="${MODEL_COLORS[key]}" />
        <text x="${lx + 12}" y="${h - 6}" font-size="10" fill="var(--ink-secondary)">${m.label.split(" ")[0]} (${m.roc_auc.toFixed(2)})</text>
      `;
    })
    .join("");

  $("chart-roc").innerHTML = `
    <svg viewBox="0 0 ${w} ${h}" width="100%" height="${h}">
      <rect x="${pad}" y="14" width="${plotW}" height="${plotH}" fill="none" stroke="var(--chart-grid)" />
      <line x1="${pad}" y1="${14 + plotH}" x2="${pad + plotW}" y2="14" stroke="var(--chart-muted-bar)" stroke-dasharray="4 4" />
      ${paths}
      ${legend}
    </svg>
  `;
}

async function retrainModels() {
  if (state.staticMode) {
    showToast("Live retraining runs on Python backend (python run.py); static GitHub demo uses pre-trained models.");
    return;
  }
  const btn = $("btn-retrain");
  btn.disabled = true;
  btn.textContent = "Training 4 Classifiers...";
  try {
    const split = $("retrain-split").value;
    const fileInput = $("retrain-file");
    let data;
    if (fileInput.files && fileInput.files[0]) {
      const form = new FormData();
      form.append("test_size", split);
      form.append("file", fileInput.files[0]);
      data = await fetchJSON("/api/retrain", { method: "POST", body: form });
    } else {
      data = await fetchJSON("/api/retrain", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ test_size: Number(split) }),
      });
    }
    state.report = data.report;
    state.eda = data.eda;
    state.activeModel = data.report.best_model;
    state.inspectedModel = data.report.best_model;
    renderEDA(data.eda, data.report.audit);
    renderModelsSection();
    syncModelSegmented();
    const best = data.report.models[data.report.best_model];
    $("nav-active-model").textContent = `${best.label} (${(best.roc_auc * 100).toFixed(1)}% AUC)`;
    showToast(`Retrained all 4 models (${Math.round(Number(split) * 100)}% test split)`);
  } catch (err) {
    showToast(err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "Retrain All 4 Models";
  }
}

/* ---------- Watchlist CRM (SQLite) ---------- */

async function loadWatchlist() {
  let data;
  if (state.staticMode) {
    data = computeStaticWatchlistPayload(state.watchlistRisk, state.watchlistSearch);
  } else {
    const params = new URLSearchParams({
      risk: state.watchlistRisk,
      q: state.watchlistSearch,
    });
    data = await fetchJSON(`/api/watchlist?${params.toString()}`);
  }
  const s = data.summary;

  $("wl-total").textContent = s.total_accounts.toLocaleString();
  $("wl-alerts").textContent = s.open_alerts.toLocaleString();
  $("wl-saved").textContent = s.accounts_saved.toLocaleString();
  $("wl-mrr-saved").textContent = formatMoney(s.mrr_saved);
  $("kpi-mrr-risk").textContent = formatMoney(s.mrr_at_risk);
  $("kpi-open-alerts").textContent = `${s.open_alerts} open high-risk alerts`;

  const tbody = $("watchlist-tbody");
  if (!data.accounts.length) {
    tbody.innerHTML = `<tr><td colspan="8" style="text-align:center;color:var(--ink-secondary);padding:28px;">No matching customer accounts found.</td></tr>`;
    return;
  }

  tbody.innerHTML = data.accounts
    .slice(0, 25)
    .map((acc) => {
      const statuses = ["Open", "Offer Sent", "Retained", "Monitoring", "Churned"];
      const options = statuses
        .map((st) => `<option value="${st}" ${acc.retention_status === st ? "selected" : ""}>${st}</option>`)
        .join("");
      return `
        <tr>
          <td><strong>${acc.customer_id}</strong></td>
          <td>
            <div>${acc.contract}</div>
            <div style="font-size:12px;color:var(--ink-secondary);">${acc.internet_service} · ${acc.payment_method}</div>
          </td>
          <td class="tabular">${acc.tenure} mo</td>
          <td class="tabular">${formatMoney(acc.monthly_charges)}</td>
          <td>
            <span class="tier-pill ${tierClass(acc.risk_tier)} tabular">${acc.churn_probability.toFixed(1)}% · ${acc.risk_tier}</span>
          </td>
          <td>
            <select class="inline-select wl-status" data-id="${acc.customer_id}">${options}</select>
          </td>
          <td>
            <input type="text" class="inline-input wl-action" data-id="${acc.customer_id}" value="${acc.retention_action || ""}" placeholder="e.g. 12% loyalty credit" />
          </td>
          <td>
            <button type="button" class="btn btn-secondary btn-sm wl-save" data-id="${acc.customer_id}">Save</button>
          </td>
        </tr>
      `;
    })
    .join("");

  tbody.querySelectorAll(".wl-save").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const id = btn.dataset.id;
      const status = tbody.querySelector(`.wl-status[data-id="${id}"]`).value;
      const action = tbody.querySelector(`.wl-action[data-id="${id}"]`).value;
      if (state.staticMode) {
        const list = getStaticWatchlistAccounts().map((acc) =>
          acc.customer_id === id ? { ...acc, retention_status: status, retention_action: action } : acc
        );
        localStorage.setItem("churn_static_watchlist", JSON.stringify(list));
      } else {
        await fetchJSON("/api/watchlist/action", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            customer_id: id,
            retention_status: status,
            retention_action: action,
          }),
        });
      }
      showToast(`Updated ${id} → ${status}`);
      await loadWatchlist();
    });
  });
}

/* ---------- Batch CSV Scoring ---------- */

async function handleBatchFile(file) {
  if (!file) return;
  try {
    let res;
    if (state.staticMode) {
      const text = await file.text();
      const rows = parseCSVText(text);
      if (!rows.length) throw new Error("CSV file has no customer rows.");
      const scored = rows.map((r, idx) => {
        const cid = r.customerID || `CUST-${1000 + idx}`;
        const monthly = Number(r.MonthlyCharges || 50);
        const tenure = Number(r.tenure || 1);
        const payload = { ...state.staticModel.neutral_baseline, ...r, customerID: cid, MonthlyCharges: monthly, tenure };
        const prob = predictProbJS(payload);
        return {
          ...payload,
          ChurnProbabilityPct: Number((prob * 100).toFixed(2)),
          PredictedChurn: prob >= 0.5 ? "Yes" : "No",
          RiskTier: classifyRiskTierJS(prob),
          AnnualRevenueAtRisk: Number((monthly * 12 * prob).toFixed(2)),
        };
      });
      scored.sort((a, b) => b.ChurnProbabilityPct - a.ChurnProbabilityPct);
      const flagged = scored.filter((r) => r.PredictedChurn === "Yes");
      const mrrAtRisk = flagged.reduce((sum, r) => sum + Number(r.MonthlyCharges || 0), 0);
      const headers = Object.keys(scored[0]);
      const csvLines = [headers.join(","), ...scored.map((r) => headers.map((h) => r[h]).join(","))];
      res = {
        summary: {
          total_scored: scored.length,
          churn_flagged: flagged.length,
          churn_rate_pct: Number(((flagged.length / scored.length) * 100).toFixed(1)),
          mrr_at_risk: Number(mrrAtRisk.toFixed(2)),
        },
        rows: scored.slice(0, 50),
        csv_content: csvLines.join("\n"),
      };
    } else {
      const form = new FormData();
      form.append("file", file);
      form.append("model_key", state.activeModel);
      res = await fetchJSON("/api/batch-score", { method: "POST", body: form });
    }
    state.batchCsvContent = res.csv_content;
    const s = res.summary;
    $("batch-summary-text").innerHTML = `
      <strong>${s.total_scored}</strong> customers scored ·
      <strong style="color:var(--danger);">${s.churn_flagged}</strong> flagged to churn (${s.churn_rate_pct}%) ·
      <strong>${formatMoney(s.mrr_at_risk)}</strong> monthly revenue at risk
    `;
    $("batch-tbody").innerHTML = res.rows
      .slice(0, 20)
      .map(
        (r) => `
        <tr>
          <td><strong>${r.customerID}</strong></td>
          <td>${r.Contract}</td>
          <td class="tabular">${r.tenure} mo</td>
          <td class="tabular">${formatMoney(r.MonthlyCharges)}</td>
          <td class="tabular"><strong>${Number(r.ChurnProbabilityPct).toFixed(1)}%</strong></td>
          <td><span class="tier-pill ${tierClass(r.RiskTier)}">${r.RiskTier}</span></td>
          <td class="tabular">${formatMoney(r.AnnualRevenueAtRisk)}</td>
        </tr>
      `
      )
      .join("");
    $("batch-results").style.display = "block";
    showToast(`Scored ${s.total_scored} records from ${file.name}`);
  } catch (err) {
    showToast(err.message);
  }
}

/* ---------- Event Wiring ---------- */

function bindEvents() {
  document.querySelectorAll("#preset-buttons button").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#preset-buttons button").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      applyPreset(btn.dataset.preset);
      runPrediction(false);
    });
  });

  document.querySelectorAll("#model-segmented button").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (state.staticMode && btn.dataset.model !== "logistic_regression") {
        showToast("Static GitHub Pages demo runs Logistic Regression (0.9193 AUC) natively in-browser.");
        state.activeModel = "logistic_regression";
        syncModelSegmented();
        return;
      }
      state.activeModel = btn.dataset.model;
      syncModelSegmented();
      runPrediction(false);
    });
  });

  $("f-tenure").addEventListener("input", updateSliderLabels);
  $("f-monthly").addEventListener("input", updateSliderLabels);

  $("predict-form").addEventListener("submit", (e) => {
    e.preventDefault();
    runPrediction(true);
  });

  $("threshold-slider").addEventListener("input", (e) => {
    state.threshold = Number(e.target.value);
    renderModelDiagnostics();
  });

  $("retrain-file").addEventListener("change", (e) => {
    const file = e.target.files[0];
    $("retrain-file-name").textContent = file ? file.name : "";
  });

  $("btn-retrain").addEventListener("click", retrainModels);

  document.querySelectorAll("#wl-filters button").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#wl-filters button").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.watchlistRisk = btn.dataset.risk;
      loadWatchlist();
    });
  });

  let searchTimer;
  $("wl-search").addEventListener("input", (e) => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => {
      state.watchlistSearch = e.target.value;
      loadWatchlist();
    }, 240);
  });

  const dz = $("batch-dropzone");
  dz.addEventListener("dragover", (e) => {
    e.preventDefault();
    dz.classList.add("dragover");
  });
  dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
  dz.addEventListener("drop", (e) => {
    e.preventDefault();
    dz.classList.remove("dragover");
    handleBatchFile(e.dataTransfer.files[0]);
  });
  $("batch-file").addEventListener("change", (e) => handleBatchFile(e.target.files[0]));

  $("btn-download-batch").addEventListener("click", () => {
    if (!state.batchCsvContent) return;
    const blob = new Blob([state.batchCsvContent], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "scored_customer_churn.csv";
    a.click();
    URL.revokeObjectURL(url);
  });

  $("theme-toggle").addEventListener("click", () => {
    const current = document.documentElement.getAttribute("data-theme") || "light";
    const next = current === "dark" ? "light" : "dark";
    localStorage.setItem("churn_theme", next);
    applyTheme(next);
  });

  // Active nav link on scroll
  const sections = ["overview", "predict", "explorer", "models", "retention", "batch"];
  window.addEventListener(
    "scroll",
    () => {
      const scrollY = window.scrollY + 120;
      let current = "overview";
      for (const id of sections) {
        const el = $(id);
        if (el && el.offsetTop <= scrollY) current = id;
      }
      document.querySelectorAll(".nav-links a").forEach((a) => {
        a.classList.toggle("active", a.getAttribute("href") === `#${current}`);
      });
    },
    { passive: true }
  );
}

document.addEventListener("DOMContentLoaded", () => {
  initTheme();
  applyPreset("high_risk");
  bindEvents();
  loadOverview().catch((err) => showToast(`Initialization error: ${err.message}`));
});
