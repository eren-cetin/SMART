// Copy button for the BibTeX block.
//
// navigator.clipboard needs a secure context (https or localhost); GitHub Pages is
// https, but a plain-http preview is not, so selecting the text and running the
// legacy copy command is the fallback.
(function () {
  'use strict';

  var FEEDBACK_MS = 1500;

  function legacyCopy(text) {
    var area = document.createElement('textarea');
    area.value = text;
    area.setAttribute('readonly', '');
    area.style.position = 'fixed';
    area.style.opacity = '0';
    document.body.appendChild(area);
    area.select();
    var ok = document.execCommand('copy');
    document.body.removeChild(area);
    return ok ? Promise.resolve() : Promise.reject(new Error('copy command failed'));
  }

  function copy(text) {
    if (navigator.clipboard && window.isSecureContext) return navigator.clipboard.writeText(text);
    return legacyCopy(text);
  }

  document.addEventListener('DOMContentLoaded', function () {
    document.querySelectorAll('.bibtex-block').forEach(function (block) {
      var button = block.querySelector('.copy-button');
      var label = button.querySelector('.copy-button-text');
      var code = block.querySelector('code');

      button.addEventListener('click', function () {
        copy(code.textContent).then(function () {
          label.textContent = 'Copied!';
        }, function () {
          label.textContent = 'Press Ctrl+C';
        }).then(function () {
          setTimeout(function () { label.textContent = 'Copy'; }, FEEDBACK_MS);
        });
      });
    });
  });
})();
