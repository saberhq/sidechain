// The carousel shortcode's arrows and counter. The row scrolls without it.
(function () {
  function start() {
    Array.prototype.forEach.call(document.querySelectorAll('.sc-carousel'), function (root) {
      var track = root.querySelector('.sc-carousel-track');
      var bar = root.querySelector('.sc-carousel-bar');
      if (!track || !bar) return;
      var slides = Array.prototype.slice.call(track.querySelectorAll('.sc-slide'));
      if (slides.length < 2) return;
      var count = bar.querySelector('.sc-carousel-count');
      var prev = bar.querySelector('[data-dir="-1"]');
      var next = bar.querySelector('[data-dir="1"]');
      function index() {
        var x = track.scrollLeft, best = 0, d = Infinity;
        slides.forEach(function (s, i) { var e = Math.abs(s.offsetLeft - x); if (e < d) { d = e; best = i; } });
        return best;
      }
      var want = null, settle = null;
      function go(i) {
        i = Math.max(0, Math.min(slides.length - 1, i));
        want = i;
        clearTimeout(settle);
        settle = setTimeout(function () { want = null; }, 700);
        track.scrollTo({ left: slides[i].offsetLeft });
      }
      function step(d) { go((want === null ? index() : want) + d); }
      function paint() {
        var i = index();
        count.textContent = (i + 1) + ' / ' + slides.length;
        prev.disabled = i === 0;
        next.disabled = i === slides.length - 1;
      }
      var ticking = false;
      track.addEventListener('scroll', function () {
        if (ticking) return;
        ticking = true;
        requestAnimationFrame(function () { ticking = false; paint(); });
      }, { passive: true });
      prev.addEventListener('click', function () { step(-1); });
      next.addEventListener('click', function () { step(1); });
      track.addEventListener('keydown', function (e) {
        if (e.key === 'ArrowRight') { step(1); e.preventDefault(); }
        else if (e.key === 'ArrowLeft') { step(-1); e.preventDefault(); }
      });
      bar.hidden = false;
      paint();
    });
  }
  if (document.readyState === 'loading') { document.addEventListener('DOMContentLoaded', start); } else { start(); }
})();
