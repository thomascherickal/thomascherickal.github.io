/**
 * test_development_pricing.js - Unit & DOM Simulation Tests for Standalone
 * Development Pricing Calculator (18 niche projects, 100% V8 Code Coverage).
 * Strict Repo Compliance: Zero emojis, zero em-dashes.
 */

const fs = require('fs');
const path = require('path');
const vm = require('vm');
const DevPricingCalculator = require('../../development-pricing-calculator.js');

function makeElement(extra) {
  const listeners = {};
  const classes = new Set();
  const attrs = {};
  const children = [];
  return Object.assign({
    textContent: "",
    innerHTML: "",
    value: "",
    checked: false,
    style: { display: "" },
    children: children,
    appendChild: function (child) { children.push(child); return child; },
    classList: {
      toggle: function (cls, force) {
        if (force) classes.add(cls);
        else classes.delete(cls);
      },
      contains: function (cls) { return classes.has(cls); }
    },
    getAttribute: function (k) { return attrs[k] || null; },
    setAttribute: function (k, v) { attrs[k] = String(v); },
    addEventListener: function (ev, fn) { listeners[ev] = fn; },
    trigger: function (ev) { if (listeners[ev]) listeners[ev](); }
  }, extra || {});
}

function buildMockDocument(readyState) {
  const discBtns = ["python-ai", "go-cloud", "rust-systems"].map(function (d) {
    const b = makeElement();
    b.setAttribute("data-dev-discipline", d);
    return b;
  });

  const tierBtns = [1, 2, 3, 4, 5, 6].map(function (t) {
    const b = makeElement();
    b.setAttribute("data-dev-tier", String(t));
    return b;
  });

  const addonBoxes = ["security-audit", "perf-benchmark", "handover-training"].map(function (id) {
    return makeElement({ value: id, checked: false });
  });

  const byId = {
    "dev-calc-scope": makeElement({ value: "agent-orchestrator" }),
    "dev-calc-custom-wrap": makeElement(),
    "dev-calc-custom-amount": makeElement({ value: "12000" }),
    "dev-calc-country": makeElement({ value: "1" }),
    "dev-display-price": makeElement(),
    "dev-tier-badge": makeElement(),
    "dev-base-value": makeElement(),
    "dev-discipline-val": makeElement(),
    "dev-scope-val": makeElement(),
    "dev-duration-val": makeElement(),
    "dev-applied-tier": makeElement(),
    "dev-adjustment-val": makeElement(),
    "dev-milestone-val": makeElement(),
    "dev-calc-cta": makeElement()
  };

  const docListeners = {};
  const doc = {
    readyState: readyState || "complete",
    createElement: function () { return makeElement(); },
    addEventListener: function (ev, fn) { docListeners[ev] = fn; },
    trigger: function (ev) { if (docListeners[ev]) docListeners[ev](); },
    getElementById: function (id) { return byId[id] || null; },
    querySelectorAll: function (sel) {
      if (sel === "[data-dev-discipline]") return discBtns;
      if (sel === "[data-dev-tier]") return tierBtns;
      if (sel === ".dev-addon-checkbox") return addonBoxes;
      return [];
    }
  };
  return { doc, byId, discBtns, tierBtns, addonBoxes };
}

function run(harness) {
  const { assert, setSection } = harness;
  setSection("Development Pricing Calculator (Python AI, Go Cloud, Rust Systems)");

  assert(
    "DEV_PARITY_TIERS defines all 6 PPP tiers with accurate multipliers",
    Object.keys(DevPricingCalculator.DEV_PARITY_TIERS).length === 6 &&
    DevPricingCalculator.DEV_PARITY_TIERS[1].multiplier === 1.0 &&
    DevPricingCalculator.DEV_PARITY_TIERS[2].multiplier === 0.75 &&
    DevPricingCalculator.DEV_PARITY_TIERS[3].multiplier === 0.50 &&
    DevPricingCalculator.DEV_PARITY_TIERS[4].multiplier === 0.50 &&
    DevPricingCalculator.DEV_PARITY_TIERS[5].multiplier === 0.25 &&
    DevPricingCalculator.DEV_PARITY_TIERS[6].isCustom === true,
    "DEV_PARITY_TIERS mismatch"
  );

  assert(
    "Each of the 3 disciplines defines exactly 6 focused niche projects (18 total)",
    Object.keys(DevPricingCalculator.DEV_DISCIPLINES["python-ai"].scopes).length === 6 &&
    Object.keys(DevPricingCalculator.DEV_DISCIPLINES["go-cloud"].scopes).length === 6 &&
    Object.keys(DevPricingCalculator.DEV_DISCIPLINES["rust-systems"].scopes).length === 6,
    "Expected 6 projects per discipline"
  );

  assert(
    "formatUsd handles negative, NaN, and positive amounts cleanly",
    DevPricingCalculator.formatUsd(-5) === "$0" &&
    DevPricingCalculator.formatUsd(NaN) === "$0" &&
    DevPricingCalculator.formatUsd(10000) === "$10,000",
    "formatUsd edge case mismatch"
  );

  const pyT1 = DevPricingCalculator.calculateDevPricing({ discipline: "python-ai", scope: "agent-orchestrator", tier: 1 });
  assert(
    "Python AI Multi-Agent Orchestrator Tier 1 equals $10,000 USD ($1,000 x 10 milestones)",
    pyT1.calibratedTotalUsd === 10000 && pyT1.milestoneUsd === 1000 && pyT1.savingsUsd === 0,
    `Got ${pyT1.calibratedTotalUsd} / milestone ${pyT1.milestoneUsd}`
  );

  const goT2 = DevPricingCalculator.calculateDevPricing({ discipline: "go-cloud", scope: "ai-edge-gateway", tier: 2 });
  assert(
    "Go Cloud TinyGo Cloudflare Workers AI Gateway Tier 2 (25% off) equals $10,500 USD",
    goT2.calibratedTotalUsd === 10500 && goT2.savingsUsd === 3500,
    `Got ${goT2.calibratedTotalUsd}`
  );

  const rustT3 = DevPricingCalculator.calculateDevPricing({ discipline: "rust-systems", scope: "wgpu-compute-kernel", tier: 3 });
  assert(
    "Rust Systems wgpu/WGSL Kernel Tier 3 (50% off) equals $9,000 USD",
    rustT3.calibratedTotalUsd === 9000 && rustT3.milestoneUsd === 900,
    `Got ${rustT3.calibratedTotalUsd}`
  );

  const rustT5 = DevPricingCalculator.calculateDevPricing({ discipline: "rust-systems", scope: "pyo3-accelerator", tier: 5 });
  assert(
    "Rust Systems PyO3 Accelerator Tier 5 (75% off) equals $3,000 USD",
    rustT5.calibratedTotalUsd === 3000 && rustT5.calibratedHourlyUsd === 50,
    `Got ${rustT5.calibratedTotalUsd} / hourly ${rustT5.calibratedHourlyUsd}`
  );

  const t6 = DevPricingCalculator.calculateDevPricing({ discipline: "go-cloud", scope: "finops-budget-proxy", tier: 6 });
  assert(
    "Tier 6 returns Custom Subsidized Quote with isCustomTier = true",
    t6.isCustomTier === true && t6.displayPrice === "Custom Subsidized Quote",
    `Got ${t6.displayPrice}`
  );

  const withAddons = DevPricingCalculator.calculateDevPricing({
    discipline: "python-ai",
    scope: "local-llm-stack",
    tier: 4,
    addons: ["security-audit", "perf-benchmark", "handover-training", "unknown-addon"]
  });
  assert(
    "Add-ons scale with PPP tier ($8k + $6k addons at Tier 4 50% = $7,000)",
    withAddons.totalBaseUsd === 14000 && withAddons.calibratedTotalUsd === 7000 && withAddons.activeAddons.length === 3,
    `Got base=${withAddons.totalBaseUsd}, calibrated=${withAddons.calibratedTotalUsd}`
  );

  const customScope = DevPricingCalculator.calculateDevPricing({
    discipline: "rust-systems",
    scope: "custom",
    customAmountUsd: 20000,
    tier: 2
  });
  const invalidCustom = DevPricingCalculator.calculateDevPricing({
    discipline: "rust-systems",
    scope: "custom",
    customAmountUsd: -100,
    tier: 1
  });
  assert(
    "Custom scope scales accurately at Tier 2 and clamps invalid custom amounts to 0",
    customScope.calibratedTotalUsd === 15000 && customScope.milestoneUsd === 1500 && invalidCustom.baseScopeUsd === 0,
    `Got ${customScope.calibratedTotalUsd} / invalid=${invalidCustom.baseScopeUsd}`
  );

  const fallback = DevPricingCalculator.calculateDevPricing(null);
  assert(
    "Null/malformed inputs safely fall back to Python AI default project Tier 1",
    fallback.disciplineId === "python-ai" && fallback.scopeId === "agent-orchestrator" && fallback.tierId === 1,
    `Got ${fallback.disciplineId}/${fallback.scopeId}/${fallback.tierId}`
  );

  // Node no-document guard
  const prevDoc = global.document;
  delete global.document;
  DevPricingCalculator.initDevCalculatorDOM();
  if (prevDoc !== undefined) global.document = prevDoc;

  // Simulated DOM Controller & Browser Global Bootstrap (covers 100% of browser & DOM lines)
  const calcPath = path.resolve(__dirname, '../../development-pricing-calculator.js');
  const calcSrc = fs.readFileSync(calcPath, 'utf8');

  const emptyDoc = {
    readyState: "complete",
    getElementById: function () { return null; },
    querySelectorAll: function () { return []; }
  };
  vm.runInNewContext(calcSrc, { self: {}, document: emptyDoc }, { filename: calcPath });

  const envLoading = buildMockDocument("loading");
  const browserRoot = {};
  vm.runInNewContext(calcSrc, { self: browserRoot, document: envLoading.doc }, { filename: calcPath });
  envLoading.doc.trigger("DOMContentLoaded");

  assert(
    "Browser UMD attaches DevPricingCalculator and populates 6 projects + custom option",
    Boolean(browserRoot.DevPricingCalculator) &&
    envLoading.byId["dev-display-price"].textContent === "$10,000 USD" &&
    envLoading.byId["dev-calc-scope"].children.length === 7,
    `Got ${envLoading.byId["dev-display-price"].textContent}, opts=${envLoading.byId["dev-calc-scope"].children.length}`
  );

  envLoading.discBtns[2].trigger("click");
  envLoading.tierBtns[2].trigger("click");
  envLoading.addonBoxes[0].checked = true;
  envLoading.addonBoxes[0].trigger("change");

  assert(
    "DOM controller switches to Rust Systems default ($16k) + Security Audit ($2.5k) at Tier 3 = $9,250 USD",
    envLoading.byId["dev-display-price"].textContent === "$9,250 USD" &&
    envLoading.byId["dev-calc-cta"].getAttribute("href").includes("Rust"),
    `Got ${envLoading.byId["dev-display-price"].textContent}`
  );

  envLoading.byId["dev-calc-country"].value = "6";
  envLoading.byId["dev-calc-country"].trigger("change");
  assert(
    "DOM country select switches to Tier 6 Custom Subsidized Quote",
    envLoading.byId["dev-display-price"].textContent === "Custom Subsidized Quote",
    `Got ${envLoading.byId["dev-display-price"].textContent}`
  );

  envLoading.byId["dev-calc-country"].value = "1";
  envLoading.byId["dev-calc-country"].trigger("change");
  envLoading.byId["dev-calc-scope"].value = "custom";
  envLoading.byId["dev-calc-scope"].trigger("change");
  envLoading.byId["dev-calc-custom-amount"].value = "15000";
  envLoading.byId["dev-calc-custom-amount"].trigger("input");

  assert(
    "DOM custom scope reveals custom input and recalculates ($15k + $2.5k addon = $17,500 USD)",
    envLoading.byId["dev-calc-custom-wrap"].style.display === "block" &&
    envLoading.byId["dev-display-price"].textContent === "$17,500 USD",
    `Got display=${envLoading.byId["dev-calc-custom-wrap"].style.display}, price=${envLoading.byId["dev-display-price"].textContent}`
  );
}

module.exports = { run };
