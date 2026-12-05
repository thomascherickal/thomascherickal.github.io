/* Shared Back-to-Top button visibility and IntersectionObserver scroll reveal */
(function () {
  var backTopBtn = document.getElementById("backTop");
  if (backTopBtn) {
    window.addEventListener("scroll", function () {
      if (window.scrollY > 400) {
        backTopBtn.classList.add("visible");
      } else {
        backTopBtn.classList.remove("visible");
      }
    });
  }

  if (typeof IntersectionObserver !== "undefined") {
    var observer = new IntersectionObserver(
      function (entries) {
        entries.forEach(function (entry) {
          if (entry.isIntersecting) {
            entry.target.classList.add("active");
          }
        });
      },
      { threshold: 0.1, rootMargin: "0px 0px -50px 0px" }
    );
    document.querySelectorAll(".reveal").forEach(function (el) {
      observer.observe(el);
    });
  }
})();
