/* Shared clipboard copy & delegated UI action helper across guides and pricing pages */
function copyCode(btn) {
  var win = btn && btn.closest ? btn.closest(".code-window") : null;
  if (!win) return;
  var target = win.querySelector("code") || win.querySelector("pre");
  if (!target) return;
  var text = target.innerText || target.textContent || "";
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(text).then(function () {
      var orig = btn.textContent;
      btn.textContent = "Copied!";
      setTimeout(function () {
        btn.textContent = orig;
      }, 2000);
    });
  }
}

if (typeof document !== "undefined" && document.addEventListener) {
  document.addEventListener("click", function (e) {
    var el = e.target && e.target.closest ? e.target : null;
    if (!el) return;
    var copyBtn = el.closest("[data-copy-code]");
    if (copyBtn) {
      copyCode(copyBtn);
      return;
    }
    var tierBtn = el.closest("[data-select-tier]");
    if (tierBtn && typeof window !== "undefined" && typeof window.selectTierAndScroll === "function") {
      window.selectTierAndScroll(Number(tierBtn.getAttribute("data-select-tier")));
    }
  });
}
