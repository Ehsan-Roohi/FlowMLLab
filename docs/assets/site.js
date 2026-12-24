/* Menu, unit search and players of the FlowMLLab pages. No telemetry, no other website is contacted. */
(() => {
'use strict';
const menus = document.querySelectorAll('.dd');
const close = except => menus.forEach(d => {
  if (d === except) return;
  d.classList.remove('open');
  d.querySelector('button').setAttribute('aria-expanded', 'false');
});
document.addEventListener('click', event => {
  const menu = event.target.closest('.dd');
  close(menu);
  if (menu && event.target.closest('.dd > button')) {
    menu.querySelector('button').setAttribute('aria-expanded', menu.classList.toggle('open'));
  } else if (menu && event.target.closest('a')) {
    close();
    document.activeElement.blur();
  }
});
document.addEventListener('keydown', event => { if (event.key === 'Escape') { close(); document.activeElement.blur(); } });

/* cards with a video: the whole poster is shown with a play button; the browser's controls come with the first click */
document.querySelectorAll('.talk .player').forEach(box => {
  const video = box.querySelector('video'), button = document.createElement('button');
  button.type = 'button';
  button.className = 'play';
  button.setAttribute('aria-label', 'Play: ' + (video.getAttribute('aria-label') || 'video'));
  button.innerHTML = '<svg viewBox="0 0 48 48" aria-hidden="true"><path d="M19 14.5v19l15-9.5z" fill="currentColor"/></svg>';
  video.controls = false;
  button.addEventListener('click', () => { video.controls = true; button.remove(); video.play(); video.focus(); });
  box.append(button);
});

/* moving picture of the home page: a button to stop it; it does not start by itself for readers who asked for less motion */
document.querySelectorAll('.moving').forEach(box => {
  const video = box.querySelector('video'), button = document.createElement('button');
  if (video.dataset.phone && matchMedia('(max-width:700px)').matches) video.poster = video.dataset.phone;
  button.type = 'button';
  button.className = 'stop';
  const label = () => { button.textContent = video.paused ? 'Play' : 'Pause'; };
  button.addEventListener('click', () => { if (video.paused) video.play(); else video.pause(); });
  video.addEventListener('play', label);
  video.addEventListener('pause', label);
  if (matchMedia('(prefers-reduced-motion: reduce)').matches) { video.autoplay = false; video.pause(); }
  label();
  box.append(button);
});

/* one video at a time */
const videos = [...document.querySelectorAll('.player video, video[controls]')];
videos.forEach(v => v.addEventListener('play', () => videos.forEach(o => { if (o !== v) o.pause(); })));

/* search among the units of the course */
const input = document.getElementById('unit-search');
if (input) {
  const units = [...document.querySelectorAll('#unit-list .module')], parts = [...document.querySelectorAll('#unit-list .part')];
  const status = document.getElementById('search-status');
  const filter = () => {
    const words = input.value.trim().toLocaleLowerCase().split(/\s+/).filter(Boolean);
    let shown = 0;
    for (const unit of units) {
      unit.hidden = !words.every(w => unit.dataset.search.includes(w));
      if (!unit.hidden) shown++;
    }
    for (const part of parts) part.hidden = !part.querySelector('.module:not([hidden])');
    status.textContent = words.length ? `${shown} of ${units.length} units shown` : `${units.length} units`;
    document.getElementById('no-results').hidden = shown !== 0;
  };
  document.getElementById('search-controls').hidden = false;
  input.addEventListener('input', filter);
  document.getElementById('clear-search').addEventListener('click', () => { input.value = ''; filter(); input.focus(); });
  filter();
}
})();
