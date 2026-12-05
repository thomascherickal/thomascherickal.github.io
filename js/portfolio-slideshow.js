/* Shared slideshow controller for portfolio/*.html screenshot carousels */
(function () {
  var slides = Array.prototype.slice.call(document.querySelectorAll(".pf-slide"));
  var dots = Array.prototype.slice.call(document.querySelectorAll(".pf-dot"));
  var prevBtn = document.getElementById("pfPrevBtn");
  var nextBtn = document.getElementById("pfNextBtn");
  if (!slides.length) return;
  var current = 0;

  function showSlide(index) {
    current = (index + slides.length) % slides.length;
    slides.forEach(function (s, i) {
      s.style.display = i === current ? "block" : "none";
    });
    dots.forEach(function (d, i) {
      if (i === current) {
        d.classList.add("is-active");
      } else {
        d.classList.remove("is-active");
      }
    });
  }

  if (prevBtn) {
    prevBtn.addEventListener("click", function () {
      showSlide(current - 1);
    });
  }
  if (nextBtn) {
    nextBtn.addEventListener("click", function () {
      showSlide(current + 1);
    });
  }
  dots.forEach(function (d) {
    d.addEventListener("click", function () {
      var idx = parseInt(d.getAttribute("data-target"), 10);
      if (!isNaN(idx)) showSlide(idx);
    });
  });

  document.addEventListener("keydown", function (e) {
    if (e.key === "ArrowLeft") showSlide(current - 1);
    if (e.key === "ArrowRight") showSlide(current + 1);
  });
})();
