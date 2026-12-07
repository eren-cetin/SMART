// Side-by-side video comparisons for the project page.
//
// Each .compare-grid-block in index.html holds several videos that must play in
// lockstep. Its [data-action="toggle"] button, or a click on any of its videos,
// pauses or resumes the whole block, and a shared timeline below the videos seeks
// all of them at once.
//
// A block with data-context-end (seconds) marks where its ground-truth context ends
// and generation starts: a line on the timeline, and the generated videos (all but
// the first) are dimmed while the playback position is still in the context.
// data-context-rate (e.g. 4) additionally plays the context that many times faster,
// and data-generation-rate (e.g. 2) the generated part after it. The timeline then
// runs on watch time rather than video time, so each part takes 1/rate of its length
// on the bar and in the time label, and dragging maps back to video time.
//
// Videos that buffer from the network each on their own clock stall at different
// moments, so a group drifts apart however it is re-synced. A block therefore
// downloads all of its videos in full first, behind a loading overlay with one
// progress bar, and plays from those in-memory copies: playback cannot wait on the
// network, and re-seeking a follower is instant. If a video still stalls, the
// whole group holds until every video can play again.
//
// Loading starts once a block scrolls into view, so a visitor only downloads the
// comparisons they look at. A block plays while visible and pauses when it leaves;
// a block the visitor paused stays paused.
(function () {
  'use strict';

  var MAX_DRIFT_S = 0.1;    // about one frame at 8 fps: re-seek a follower this far off the leader
  var VISIBLE_RATIO = 0.25;  // share of a block that must be on screen for it to load and play
  var THUMB_HALF_PX = 8;     // half the slider thumb width, by which browsers inset the range track

  // Resolve once the video can play through without waiting for more data.
  function whenReady(video) {
    if (video.readyState >= 4) return Promise.resolve();
    return new Promise(function (resolve) {
      video.addEventListener('canplaythrough', resolve, { once: true });
      video.addEventListener('error', resolve, { once: true });  // a broken file must not stall the block
    });
  }

  // Download url in full, reporting (loaded, total) bytes; total is 0 when the server does not say.
  function download(url, onProgress) {
    return fetch(url).then(function (response) {
      if (!response.ok || !response.body) throw new Error('cannot stream ' + url);
      var total = Number(response.headers.get('Content-Length')) || 0;
      var type = response.headers.get('Content-Type') || 'video/mp4';
      var reader = response.body.getReader();
      var chunks = [];
      var loaded = 0;
      onProgress(0, total);

      function pump() {
        return reader.read().then(function (part) {
          if (part.done) return new Blob(chunks, { type: type });
          chunks.push(part.value);
          loaded += part.value.length;
          onProgress(loaded, total);
          return pump();
        });
      }
      return pump();
    });
  }

  function formatTime(seconds) {
    var s = Math.max(0, Math.floor(seconds || 0));
    return Math.floor(s / 60) + ':' + String(s % 60).padStart(2, '0');
  }

  // The timeline below a block's videos: one slider and a time label for the whole group.
  function makeTimeline(block) {
    var row = document.createElement('div');
    row.className = 'compare-timeline';
    row.innerHTML = '<div class="compare-track">' +
      '<input type="range" min="0" max="0" step="any" value="0" ' +
      'aria-label="Playback position of these videos" disabled>' +
      '<span class="compare-context-mark" title="Context ends, generation starts" hidden></span>' +
      '</div>' +
      '<span class="compare-time">0:00 / 0:00</span>';
    block.appendChild(row);
    return {
      input: row.querySelector('input'),
      mark: row.querySelector('.compare-context-mark'),
      label: row.querySelector('.compare-time')
    };
  }

  // The overlay covering a block's videos while they load.
  function makeOverlay(stage) {
    var overlay = document.createElement('div');
    overlay.className = 'compare-loading';
    overlay.innerHTML = '<div class="compare-loading-bar"><span></span></div>' +
      '<div class="compare-loading-text">Waiting to load</div>';
    stage.appendChild(overlay);
    var bar = overlay.querySelector('.compare-loading-bar span');
    var text = overlay.querySelector('.compare-loading-text');
    return {
      progress: function (loaded, total) {
        if (total > 0) {
          var percent = Math.floor(loaded / total * 100);
          bar.style.width = percent + '%';
          text.textContent = 'Loading videos ' + percent + '%';
        } else {
          text.textContent = 'Loading videos ' + (loaded / 1e6).toFixed(1) + ' MB';
        }
      },
      message: function (message) { text.textContent = message; },
      hide: function () { overlay.classList.add('is-done'); }
    };
  }

  function initBlock(block) {
    var videos = Array.from(block.querySelectorAll('video'));
    var toggle = block.querySelector('[data-action="toggle"]');
    var overlay = makeOverlay(block.querySelector('.compare-stage'));
    var timeline = makeTimeline(block);
    var contextEnd = Number(block.dataset.contextEnd) || 0;
    var contextRate = contextEnd > 0 ? Number(block.dataset.contextRate) || 1 : 1;
    var generationRate = Number(block.dataset.generationRate) || 1;
    if (contextEnd > 0) block.classList.add('is-context');
    var leader = videos[0];
    var visible = false;
    var userPaused = false;
    var holding = false;
    var ready = null;
    var scrubbing = false;
    var resumeAfterScrub = false;

    // Download every video, swap in the in-memory copies, and resolve once all can play through.
    function load() {
      if (ready) return ready;
      var loaded = videos.map(function () { return 0; });
      var totals = videos.map(function () { return 0; });

      function report() {
        var sum = function (xs) { return xs.reduce(function (a, b) { return a + b; }, 0); };
        var allKnown = totals.every(function (t) { return t > 0; });
        overlay.progress(sum(loaded), allKnown ? sum(totals) : 0);
      }

      var downloads = videos.map(function (video, i) {
        return download(video.currentSrc || video.src, function (bytes, total) {
          loaded[i] = bytes;
          totals[i] = total;
          report();
        }).then(function (blob) {
          video.src = URL.createObjectURL(blob);
        });
      });

      ready = Promise.all(downloads).catch(function () {
        // Streaming failed (e.g. a file:// preview): let the browser buffer each video fully instead.
        overlay.message('Buffering videos');
        videos.forEach(function (v) { v.preload = 'auto'; v.load(); });
      }).then(function () {
        overlay.message('Preparing playback');
        videos.forEach(function (v) { v.preload = 'auto'; });
        return Promise.all(videos.map(whenReady));
      }).then(function () {
        videos.forEach(function (v) { v.currentTime = 0; });
        timeline.input.disabled = false;
        showTime();
        overlay.hide();
      });
      return ready;
    }

    // The button holds a pause and a play icon; CSS shows one of them from .is-paused.
    function showState(paused) {
      toggle.classList.toggle('is-paused', paused);
      toggle.setAttribute('aria-label', paused ? 'Play these videos' : 'Pause these videos');
    }

    // Watch time compresses the context by contextRate and the generated part by generationRate;
    // video time is what the <video> elements use.
    function toWatch(t) {
      return t < contextEnd ? t / contextRate : contextEnd / contextRate + (t - contextEnd) / generationRate;
    }

    function toMedia(w) {
      var contextWatch = contextEnd / contextRate;
      return w < contextWatch ? w * contextRate : contextEnd + (w - contextWatch) * generationRate;
    }

    // The context plays at contextRate and the generated part at generationRate, for every video alike.
    function applyRate() {
      var rate = leader.currentTime < contextEnd ? contextRate : generationRate;
      videos.forEach(function (v) { if (v.playbackRate !== rate) v.playbackRate = rate; });
    }

    // A follower may drift by about one frame of playback, which spans more video time when sped up.
    function maxDrift() {
      return MAX_DRIFT_S * leader.playbackRate;
    }

    // Realign drifted followers before starting, so the group resumes on one clock.
    function playAll() {
      applyRate();
      videos.forEach(function (v) {
        if (v !== leader && Math.abs(v.currentTime - leader.currentTime) > maxDrift()) {
          v.currentTime = leader.currentTime;
        }
        v.play().catch(function () {});
      });
      showState(false);
    }

    function pauseAll() {
      videos.forEach(function (v) { v.pause(); });
      showState(true);
    }

    function update() {
      if (visible && !userPaused) {
        load().then(function () { if (visible && !userPaused && !holding) playAll(); });
      } else {
        pauseAll();
      }
    }

    function togglePlayback() {
      userPaused = !leader.paused;
      update();
    }

    // One stalled video holds the whole group, which resumes aligned once every video can play.
    // A wait caused by our own re-seek of a follower is momentary and is not a stall.
    function hold(event) {
      if (holding || leader.paused || event.target.seeking) return;
      holding = true;
      videos.forEach(function (v) { v.pause(); });
      Promise.all(videos.map(whenReady)).then(function () {
        holding = false;
        update();
      });
    }

    // The slider follows the leader in watch time, except while the visitor is dragging it.
    function showTime() {
      var duration = toWatch(leader.duration || 0);
      timeline.input.max = duration;
      if (!scrubbing) timeline.input.value = toWatch(leader.currentTime);
      var watched = Number(timeline.input.value);
      timeline.label.textContent = formatTime(watched) + ' / ' + formatTime(duration);
      if (contextEnd > 0) {
        block.classList.toggle('is-context', toMedia(watched) < contextEnd);
        if (duration > 0) {
          // The range track is inset by half the thumb width (THUMB_HALF_PX) on each side.
          var fraction = Math.min(1, toWatch(contextEnd) / duration);
          timeline.mark.style.left = 'calc(' + THUMB_HALF_PX + 'px + (100% - ' + (2 * THUMB_HALF_PX) + 'px) * ' +
            fraction + ')';
          timeline.mark.hidden = false;
        }
      }
    }

    // Dragging pauses the group and seeks every video to the same time; releasing resumes it if it was playing.
    timeline.input.addEventListener('input', function () {
      if (!scrubbing) {
        scrubbing = true;
        resumeAfterScrub = !leader.paused;
        videos.forEach(function (v) { v.pause(); });
      }
      var time = toMedia(Number(timeline.input.value));
      videos.forEach(function (v) { v.currentTime = time; });
      showTime();
    });

    timeline.input.addEventListener('change', function () {
      scrubbing = false;
      if (resumeAfterScrub) update();
    });

    leader.addEventListener('loadedmetadata', showTime);
    leader.addEventListener('timeupdate', function () {
      showTime();
      if (scrubbing) return;
      videos.slice(1).forEach(function (v) {
        if (Math.abs(v.currentTime - leader.currentTime) > maxDrift()) v.currentTime = leader.currentTime;
      });
    });

    // timeupdate fires only a few times a second, which at a sped-up context would switch back to
    // normal speed several frames late; check every animation frame while the group plays instead.
    // Exactly one loop runs per block: a pause and resume within one frame (a hold, or scrolling away
    // and back) must not start a second loop next to one that never saw the pause, or the loops pile
    // up and the page stutters.
    var ticking = false;

    function tick() {
      if (leader.paused) {
        ticking = false;
        return;
      }
      applyRate();
      showTime();
      requestAnimationFrame(tick);
    }

    if (contextRate !== generationRate) {
      leader.addEventListener('play', function () {
        if (ticking) return;
        ticking = true;
        requestAnimationFrame(tick);
      });
    }

    leader.addEventListener('ended', function () {
      leader.currentTime = 0;
      update();
    });

    videos.forEach(function (v) {
      v.addEventListener('waiting', hold);
      v.addEventListener('click', togglePlayback);
    });
    toggle.addEventListener('click', togglePlayback);

    if ('IntersectionObserver' in window) {
      new IntersectionObserver(function (entries) {
        visible = entries[0].intersectionRatio >= VISIBLE_RATIO;
        update();
      }, { threshold: VISIBLE_RATIO }).observe(block);
    } else {
      visible = true;
      update();
    }
  }

  document.addEventListener('DOMContentLoaded', function () {
    document.querySelectorAll('.compare-grid-block').forEach(initBlock);
  });
})();
