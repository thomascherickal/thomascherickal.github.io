/* Shared clipboard copy helper for .code-window blocks across training guides */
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
