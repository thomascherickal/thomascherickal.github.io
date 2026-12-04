/**
 * development-pricing-calculator.js - Standalone 6-Tier Parity Calculator for
 * Focused Python AI, Go Cloud, and Rust Systems Software Projects (6 niche
 * projects per language, standard US baseline, highly modular, 100% test coverage).
 *
 * Strict Repo Compliance: Zero emojis, zero em-dashes.
 */

(function (root, factory) {
  if (typeof module === 'object' && module.exports) {
    module.exports = factory();
  } else {
    root.DevPricingCalculator = factory();
  }
}(typeof self !== 'undefined' ? self : this, function () {
  "use strict";

  const DEV_PARITY_TIERS = {
    1: { id: 1, name: "Tier 1: High-Income Economies (USA, UK, EU, etc.)", shortName: "Tier 1 (100% US Baseline)", multiplier: 1.00, discountPercent: 0, isCustom: false },
    2: { id: 2, name: "Tier 2: Upper-Middle-Income (Brazil, Malaysia, etc.)", shortName: "Tier 2 (75% / 25% Off)", multiplier: 0.75, discountPercent: 25, isCustom: false },
    3: { id: 3, name: "Tier 3: Lower-Middle & Low-Income (India, Egypt, etc.)", shortName: "Tier 3 (50% / 50% Off)", multiplier: 0.50, discountPercent: 50, isCustom: false },
    4: { id: 4, name: "Tier 4: Early-Stage Tech Startups (<$1M Funding)", shortName: "Tier 4 Startups (50% Off)", multiplier: 0.50, discountPercent: 50, isCustom: false },
    5: { id: 5, name: "Tier 5: Colleges, Universities & Non-Profits", shortName: "Tier 5 Academia (75% Off)", multiplier: 0.25, discountPercent: 75, isCustom: false },
    6: { id: 6, name: "Tier 6: Crisis-Affected Regions & UN LDCs", shortName: "Tier 6 Relief (Custom)", multiplier: 0.10, discountPercent: 90, isCustom: true }
  };

  const DEV_DISCIPLINES = {
    "python-ai": {
      id: "python-ai",
      name: "Python AI Engineer Project",
      hourlyRateUsd: 150,
      defaultScope: "agent-orchestrator",
      scopes: {
        "local-llm-stack": { id: "local-llm-stack", label: "Local LLM Serving Stack (Ollama / vLLM)", baseUsd: 8000, duration: "1-2 Weeks (~55 hrs)" },
        "eval-tdd-harness": { id: "eval-tdd-harness", label: "Deterministic LLM Evaluation & TDD Suite", baseUsd: 9000, duration: "1-2 Weeks (~60 hrs)" },
        "agent-orchestrator": { id: "agent-orchestrator", label: "Multi-Agent Orchestrator & MCP Server", baseUsd: 10000, duration: "2 Weeks (~65 hrs)" },
        "fastapi-llm-gateway": { id: "fastapi-llm-gateway", label: "Typed FastAPI AI Microservice", baseUsd: 11000, duration: "2 Weeks (~75 hrs)" },
        "lora-finetune": { id: "lora-finetune", label: "LoRA / QLoRA Fine-Tuning & Eval Pipeline", baseUsd: 14000, duration: "2-3 Weeks (~95 hrs)" },
        "graphrag-pipeline": { id: "graphrag-pipeline", label: "Private GraphRAG & Citation Engine", baseUsd: 15000, duration: "3 Weeks (~100 hrs)" }
      }
    },
    "go-cloud": {
      id: "go-cloud",
      name: "Go Cloud Engineer Project",
      hourlyRateUsd: 175,
      defaultScope: "ai-edge-gateway",
      scopes: {
        "k8s-otel-service": { id: "k8s-otel-service", label: "Distroless Kubernetes & OpenTelemetry Service", baseUsd: 10000, duration: "1-2 Weeks (~55 hrs)" },
        "finops-budget-proxy": { id: "finops-budget-proxy", label: "Per-Team AI FinOps & Budget Control Proxy", baseUsd: 12000, duration: "2 Weeks (~70 hrs)" },
        "sse-streaming-broker": { id: "sse-streaming-broker", label: "Concurrent SSE & WebSocket Stream Broker", baseUsd: 13000, duration: "2 Weeks (~75 hrs)" },
        "pii-redaction-proxy": { id: "pii-redaction-proxy", label: "Zero-Trust PII & Secret Redaction Proxy", baseUsd: 13500, duration: "2 Weeks (~78 hrs)" },
        "ai-edge-gateway": { id: "ai-edge-gateway", label: "TinyGo Cloudflare Workers AI Gateway", baseUsd: 14000, duration: "2-3 Weeks (~80 hrs)" },
        "grpc-microservice": { id: "grpc-microservice", label: "High-Throughput gRPC & Protobuf Service", baseUsd: 15000, duration: "2-3 Weeks (~85 hrs)" }
      }
    },
    "rust-systems": {
      id: "rust-systems",
      name: "Rust Systems Engineer Project",
      hourlyRateUsd: 200,
      defaultScope: "cpu-slm-runner",
      scopes: {
        "pyo3-accelerator": { id: "pyo3-accelerator", label: "PyO3 / Maturin Native Python Accelerator", baseUsd: 12000, duration: "2 Weeks (~60 hrs)" },
        "wasm-security-engine": { id: "wasm-security-engine", label: "Zero-Egress WebAssembly (wasm32) Scanner", baseUsd: 14000, duration: "2 Weeks (~70 hrs)" },
        "tokio-agent-worker": { id: "tokio-agent-worker", label: "Async Tokio Agent Runtime & Sandbox Worker", baseUsd: 15000, duration: "2-3 Weeks (~75 hrs)" },
        "cpu-slm-runner": { id: "cpu-slm-runner", label: "Pure Rust CPU SLM Runner & GGUF CLI", baseUsd: 16000, duration: "2-3 Weeks (~80 hrs)" },
        "tauri-ai-desktop": { id: "tauri-ai-desktop", label: "Tauri Local-First AI Desktop Shell", baseUsd: 17000, duration: "3 Weeks (~85 hrs)" },
        "wgpu-compute-kernel": { id: "wgpu-compute-kernel", label: "Vendor-Neutral wgpu / WGSL Compute Kernel", baseUsd: 18000, duration: "3 Weeks (~90 hrs)" }
      }
    }
  };

  const DEV_ADDONS = {
    "security-audit": { id: "security-audit", label: "Zero-Trust Security & PII Redaction Hardening", baseUsd: 2500 },
    "perf-benchmark": { id: "perf-benchmark", label: "Load Testing, Profiling & Latency Benchmarks", baseUsd: 2000 },
    "handover-training": { id: "handover-training", label: "Team Handover & Architecture Runbook Workshops", baseUsd: 1500 }
  };

  function formatUsd(amount) {
    if (!Number.isFinite(amount) || amount < 0) return "$0";
    return "$" + Math.round(amount).toLocaleString("en-US");
  }

  function calculateDevPricing(params) {
    const p = params || {};
    const discKey = DEV_DISCIPLINES[p.discipline] ? p.discipline : "python-ai";
    const disc = DEV_DISCIPLINES[discKey];
    const tierId = DEV_PARITY_TIERS[p.tier] ? Number(p.tier) : 1;
    const tierInfo = DEV_PARITY_TIERS[tierId];
    const scopeKey = p.scope === "custom" ? "custom" : (disc.scopes[p.scope] ? p.scope : disc.defaultScope);

    let baseScopeUsd = 0;
    let scopeLabel = "";
    let duration = "";

    if (scopeKey === "custom") {
      const parsed = parseFloat(p.customAmountUsd);
      baseScopeUsd = Number.isFinite(parsed) && parsed > 0 ? parsed : 0;
      scopeLabel = "Custom Engineering Scope";
      duration = "Scoped by Milestone Plan";
    } else {
      const sc = disc.scopes[scopeKey];
      baseScopeUsd = sc.baseUsd;
      scopeLabel = sc.label;
      duration = sc.duration;
    }

    const addonsList = Array.isArray(p.addons) ? p.addons : [];
    let addonsBaseUsd = 0;
    const activeAddons = [];
    addonsList.forEach(function (aId) {
      if (DEV_ADDONS[aId]) {
        addonsBaseUsd += DEV_ADDONS[aId].baseUsd;
        activeAddons.push(DEV_ADDONS[aId].label);
      }
    });

    const totalBaseUsd = baseScopeUsd + addonsBaseUsd;
    const isCustomTier = tierInfo.isCustom;
    const calibratedTotalUsd = isCustomTier ? 0 : Math.round(totalBaseUsd * tierInfo.multiplier);
    const savingsUsd = isCustomTier ? 0 : Math.max(0, totalBaseUsd - calibratedTotalUsd);
    const milestoneUsd = isCustomTier ? 0 : Math.round(calibratedTotalUsd * 0.10);
    const calibratedHourlyUsd = isCustomTier ? 0 : Math.round(disc.hourlyRateUsd * tierInfo.multiplier);

    return {
      disciplineId: discKey,
      disciplineName: disc.name,
      hourlyBaseUsd: disc.hourlyRateUsd,
      calibratedHourlyUsd: calibratedHourlyUsd,
      scopeId: scopeKey,
      scopeLabel: scopeLabel,
      duration: duration,
      tierId: tierId,
      tierInfo: tierInfo,
      isCustomTier: isCustomTier,
      baseScopeUsd: baseScopeUsd,
      addonsBaseUsd: addonsBaseUsd,
      activeAddons: activeAddons,
      totalBaseUsd: totalBaseUsd,
      calibratedTotalUsd: calibratedTotalUsd,
      savingsUsd: savingsUsd,
      milestoneUsd: milestoneUsd,
      displayPrice: isCustomTier ? "Custom Subsidized Quote" : formatUsd(calibratedTotalUsd) + " USD",
      displayMilestone: isCustomTier ? "Custom (10 Milestones)" : formatUsd(milestoneUsd) + " USD x 10 Milestones ($0 Upfront)"
    };
  }

  function initDevCalculatorDOM() {
    if (typeof document === "undefined" || typeof document.getElementById !== "function") return;
    const discButtons = document.querySelectorAll("[data-dev-discipline]");
    const tierButtons = document.querySelectorAll("[data-dev-tier]");
    const scopeSelect = document.getElementById("dev-calc-scope");
    const customWrap = document.getElementById("dev-calc-custom-wrap");
    const customInput = document.getElementById("dev-calc-custom-amount");
    const countrySelect = document.getElementById("dev-calc-country");
    const addonInputs = document.querySelectorAll(".dev-addon-checkbox");

    if (!scopeSelect) return;

    const state = {
      discipline: "python-ai",
      scope: DEV_DISCIPLINES["python-ai"].defaultScope,
      tier: 1,
      customAmountUsd: 12000,
      addons: []
    };

    function populateScopeOptions() {
      const disc = DEV_DISCIPLINES[state.discipline];
      scopeSelect.innerHTML = "";
      Object.keys(disc.scopes).forEach(function (key) {
        const s = disc.scopes[key];
        const opt = document.createElement("option");
        opt.value = key;
        opt.textContent = s.label + " (" + s.duration + ") - " + formatUsd(s.baseUsd) + " US Base";
        scopeSelect.appendChild(opt);
      });
      const customOpt = document.createElement("option");
      customOpt.value = "custom";
      customOpt.textContent = "Custom Focused Scope (Enter US Baseline USD Below)";
      scopeSelect.appendChild(customOpt);
      state.scope = disc.defaultScope;
      scopeSelect.value = state.scope;
      if (customWrap) customWrap.style.display = "none";
    }

    function render() {
      const res = calculateDevPricing(state);
      const setText = function (id, val) {
        const el = document.getElementById(id);
        if (el) el.textContent = val;
      };

      setText("dev-display-price", res.displayPrice);
      setText("dev-tier-badge", res.tierInfo.shortName);
      setText("dev-base-value", formatUsd(res.totalBaseUsd) + " USD");
      setText("dev-discipline-val", res.disciplineName + " (" + (res.isCustomTier ? "Custom/hr" : formatUsd(res.calibratedHourlyUsd) + "/hr calibrated") + ")");
      setText("dev-scope-val", res.scopeLabel);
      setText("dev-duration-val", res.duration);
      setText("dev-applied-tier", res.tierInfo.name);
      setText("dev-adjustment-val", res.isCustomTier ? "Subsidized Relief (Up to 90%+ Off)" : (res.tierInfo.discountPercent === 0 ? "Standard US Rate (0% Off)" : res.tierInfo.discountPercent + "% Off (-" + formatUsd(res.savingsUsd) + " USD)"));
      setText("dev-milestone-val", res.displayMilestone);

      const cta = document.getElementById("dev-calc-cta");
      if (cta) {
        const query = "?service=" + encodeURIComponent(res.disciplineName + " - " + res.scopeLabel) + "&tier=" + res.tierId;
        cta.setAttribute("href", "contact.html" + query);
      }
    }

    discButtons.forEach(function (btn) {
      btn.addEventListener("click", function () {
        state.discipline = btn.getAttribute("data-dev-discipline") || "python-ai";
        discButtons.forEach(function (b) { b.classList.toggle("active", b === btn); });
        populateScopeOptions();
        render();
      });
    });

    tierButtons.forEach(function (btn) {
      btn.addEventListener("click", function () {
        state.tier = Number(btn.getAttribute("data-dev-tier")) || 1;
        tierButtons.forEach(function (b) { b.classList.toggle("active", b === btn); });
        render();
      });
    });

    scopeSelect.addEventListener("change", function () {
      state.scope = scopeSelect.value;
      if (customWrap) customWrap.style.display = state.scope === "custom" ? "block" : "none";
      render();
    });

    if (customInput) {
      customInput.addEventListener("input", function () {
        state.customAmountUsd = parseFloat(customInput.value) || 0;
        render();
      });
    }

    if (countrySelect) {
      countrySelect.addEventListener("change", function () {
        const t = Number(countrySelect.value);
        if (DEV_PARITY_TIERS[t]) {
          state.tier = t;
          tierButtons.forEach(function (b) { b.classList.toggle("active", Number(b.getAttribute("data-dev-tier")) === t); });
          render();
        }
      });
    }

    addonInputs.forEach(function (cb) {
      cb.addEventListener("change", function () {
        state.addons = Array.from(addonInputs).filter(function (c) { return c.checked; }).map(function (c) { return c.value; });
        render();
      });
    });

    populateScopeOptions();
    render();
  }

  if (typeof document !== "undefined") {
    if (document.readyState === "loading") {
      document.addEventListener("DOMContentLoaded", initDevCalculatorDOM);
    } else {
      initDevCalculatorDOM();
    }
  }

  return {
    DEV_PARITY_TIERS: DEV_PARITY_TIERS,
    DEV_DISCIPLINES: DEV_DISCIPLINES,
    DEV_ADDONS: DEV_ADDONS,
    formatUsd: formatUsd,
    calculateDevPricing: calculateDevPricing,
    initDevCalculatorDOM: initDevCalculatorDOM
  };
}));
