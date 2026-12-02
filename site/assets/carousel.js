// The carousel shortcode's arrows, counter and larger view. The row scrolls without it.
(function () {
  var box = null, boxImg, boxCount, boxPrev, boxNext, shown = null;

  function light() { return document.documentElement.getAttribute('data-theme') !== 'dark'; }
  function fullOf(link) { return (light() && link.getAttribute('data-light')) || link.getAttribute('href'); }
  function altOf(link) { var im = link.querySelector('img'); return im ? im.getAttribute('alt') : ''; }

  function build() {
    box = document.createElement('dialog');
    box.className = 'sc-lightbox';
    box.setAttribute('aria-label', 'Picture, larger');
    box.innerHTML = '<button type="button" class="sc-lightbox-close" aria-label="Close">&times;</button>' +
      '<button type="button" class="sc-carousel-btn sc-lightbox-prev" aria-label="Previous picture">&larr;</button>' +
      '<img class="sc-lightbox-img" alt="">' +
      '<button type="button" class="sc-carousel-btn sc-lightbox-next" aria-label="Next picture">&rarr;</button>' +
      '<span class="sc-lightbox-count"></span>';
    document.body.appendChild(box);
    boxImg = box.querySelector('.sc-lightbox-img');
    boxCount = box.querySelector('.sc-lightbox-count');
    boxPrev = box.querySelector('.sc-lightbox-prev');
    boxNext = box.querySelector('.sc-lightbox-next');
    box.querySelector('.sc-lightbox-close').addEventListener('click', function () { box.close(); });
    box.addEventListener('click', function (e) { if (e.target === box) box.close(); });
    boxPrev.addEventListener('click', function () { move(-1); });
    boxNext.addEventListener('click', function () { move(1); });
    box.addEventListener('keydown', function (e) {
      if (e.key === 'ArrowRight') { move(1); e.preventDefault(); }
      else if (e.key === 'ArrowLeft') { move(-1); e.preventDefault(); }
    });
    box.addEventListener('close', function () { if (shown) shown.go(shown.i); shown = null; });
  }
  function paintBox() {
    var link = shown.links[shown.i];
    boxImg.src = fullOf(link);
    boxImg.alt = altOf(link);
    boxCount.textContent = (shown.i + 1) + ' / ' + shown.links.length;
    boxPrev.disabled = shown.i === 0;
    boxNext.disabled = shown.i === shown.links.length - 1;
  }
  function move(d) {
    var i = shown.i + d;
    if (i < 0 || i >= shown.links.length) return;
    shown.i = i;
    paintBox();
  }

  function start() {
    Array.prototype.forEach.call(document.querySelectorAll('.sc-carousel'), function (root) {
      var track = root.querySelector('.sc-carousel-track');
      if (!track) return;
      var slides = Array.prototype.slice.call(track.querySelectorAll('.sc-slide'));
      var links = slides.map(function (s) { return s.querySelector('.sc-slide-link'); });
      var count = root.querySelector('.sc-carousel-count');
      var prev = root.querySelector('.sc-carousel-btn--prev');
      var next = root.querySelector('.sc-carousel-btn--next');
      var want = null, settle = null;
      function index() {
        var x = track.scrollLeft, best = 0, d = Infinity;
        slides.forEach(function (s, i) { var e = Math.abs(s.offsetLeft - x); if (e < d) { d = e; best = i; } });
        return best;
      }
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
        if (count) count.textContent = (i + 1) + ' / ' + slides.length;
        if (prev) prev.disabled = i === 0;
        if (next) next.disabled = i === slides.length - 1;
      }
      links.forEach(function (link, i) {
        if (!link || typeof HTMLDialogElement === 'undefined') return;
        link.addEventListener('click', function (e) {
          if (e.metaKey || e.ctrlKey || e.shiftKey || e.button) return;
          e.preventDefault();
          if (!box) build();
          shown = { links: links, i: i, go: go };
          paintBox();
          box.showModal();
        });
      });
      root.classList.add('sc-carousel--js');
      if (slides.length < 2 || !prev || !next) return;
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
      prev.hidden = next.hidden = false;
      if (count) count.hidden = false;
      paint();
    });
  }
  if (document.readyState === 'loading') { document.addEventListener('DOMContentLoaded', start); } else { start(); }
})();
