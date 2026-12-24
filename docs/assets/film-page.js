// Page of one film: play button over the poster, chapter buttons, and a mark at the chapter that is running.
(() => {
  'use strict';
  const player = document.querySelector('.player video');
  const overlay = document.querySelector('.play');
  const message = document.getElementById('status');
  const jumps = [...document.querySelectorAll('.jump')];
  let pending = null;
  overlay.hidden = false;
  player.controls = false;
  function start() {
    overlay.hidden = true;
    player.controls = true;
  }
  function seek() {
    if (pending !== null && player.readyState > 0) {
      const time = pending;
      pending = null;
      player.currentTime = time;
    }
  }
  async function play(seconds) {
    pending = seconds ?? null;
    message.textContent = '';
    start();
    const box = player.getBoundingClientRect();
    if (box.top < 0 || box.bottom > innerHeight) player.scrollIntoView({block: 'center'});
    seek();
    try {
      await player.play();
    } catch (error) {
      if (error.name !== 'AbortError') {
        overlay.hidden = false;
        message.textContent = 'Select play again or download the film to watch it offline.';
      }
    }
  }
  function mark() {
    const active = jumps.filter(button => Number(button.dataset.seconds) <= player.currentTime + .05).pop();
    for (const button of jumps) {
      if (button === active) button.setAttribute('aria-current', 'time');
      else button.removeAttribute('aria-current');
    }
  }
  player.addEventListener('loadedmetadata', seek);
  player.addEventListener('play', start);
  player.addEventListener('ended', () => { overlay.hidden = false; });
  player.addEventListener('error', () => { message.textContent = 'The film could not be loaded. Please try again or use the download link.'; }, true);
  player.addEventListener('timeupdate', mark);
  player.addEventListener('seeked', mark);
  overlay.addEventListener('click', () => { play(); player.focus({preventScroll: true}); });
  document.querySelectorAll('[data-seconds]').forEach(button =>
    button.addEventListener('click', () => play(Number(button.dataset.seconds))));
})();
