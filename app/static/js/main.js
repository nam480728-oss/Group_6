(function () {
    'use strict';

    // ---------- Helpers ----------
    const toastEl = document.getElementById('toast');
    let toastTimer;
    function toast(message) {
        if (!toastEl) return;
        toastEl.textContent = message;
        toastEl.classList.add('show');
        clearTimeout(toastTimer);
        toastTimer = setTimeout(() => toastEl.classList.remove('show'), 2200);
    }

    // Strings come from the server in the chosen language (window.I18N, see base.html).
    // A [singular, plural] pair is picked by n; {n} is replaced by n.
    function t(key, n) {
        let text = (window.I18N || {})[key] || key;
        if (Array.isArray(text)) text = n === 1 ? text[0] : text[1];
        return n === undefined ? text : text.replace('{n}', n);
    }

    // Forms that need a confirmation (e.g. clear the whole history).
    document.querySelectorAll('form[data-confirm]').forEach((form) => {
        form.addEventListener('submit', (event) => {
            if (!window.confirm(form.dataset.confirm)) event.preventDefault();
        });
    });

    function postJSON(url, body, keepalive) {
        return fetch(url, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body),
            credentials: 'same-origin',
            keepalive: Boolean(keepalive),
        }).then((response) => {
            if (!response.ok) throw new Error('HTTP ' + response.status);
            return response.json();
        });
    }

    // ---------- Sidebar: collapses on desktop, slides in on mobile ----------
    const menuToggle = document.getElementById('menu-toggle');
    const mobile = () => window.matchMedia('(max-width: 860px)').matches;
    if (localStorage.getItem('sidebar-collapsed') === '1' && !mobile()) {
        document.body.classList.add('sidebar-collapsed');
    }
    if (menuToggle) {
        menuToggle.addEventListener('click', () => {
            if (mobile()) {
                document.body.classList.toggle('sidebar-open');
            } else {
                const collapsed = document.body.classList.toggle('sidebar-collapsed');
                localStorage.setItem('sidebar-collapsed', collapsed ? '1' : '0');
            }
        });
    }
    const scrim = document.getElementById('scrim');
    if (scrim) scrim.addEventListener('click', () => document.body.classList.remove('sidebar-open'));

    // ---------- Account menu ----------
    const userMenu = document.getElementById('user-menu');
    if (userMenu) {
        const button = userMenu.querySelector('.avatar');
        button.addEventListener('click', (event) => {
            event.stopPropagation();
            const open = userMenu.classList.toggle('open');
            button.setAttribute('aria-expanded', String(open));
        });
        document.addEventListener('click', () => {
            userMenu.classList.remove('open');
            button.setAttribute('aria-expanded', 'false');
        });
        document.addEventListener('keydown', (event) => {
            if (event.key === 'Escape') userMenu.classList.remove('open');
        });
    }

    // ---------- Horizontal shelves ----------
    document.querySelectorAll('.shelf-btn').forEach((button) => {
        button.addEventListener('click', () => {
            const shelf = document.getElementById(button.dataset.shelf);
            if (shelf)
                shelf.scrollBy({
                    left: Number(button.dataset.dir) * shelf.clientWidth * 0.85,
                    behavior: 'smooth',
                });
        });
    });

    // ---------- Genre picker ----------
    const preferencesForm = document.getElementById('preferences-form');
    if (preferencesForm) {
        const counter = document.getElementById('genre-selection-count');
        preferencesForm.addEventListener('change', () => {
            const count = preferencesForm.querySelectorAll('input[name="genres"]:checked').length;
            counter.textContent = t('genresSelected', count);
        });
    }

    // ---------- Movie page ----------
    const watchRoot = document.getElementById('watch');
    if (!watchRoot) return;
    const movieId = Number(watchRoot.dataset.movieId);
    const videoId = watchRoot.dataset.videoId;

    // Like / dislike
    const reactionButtons = watchRoot.querySelectorAll('[data-reaction]');
    reactionButtons.forEach((button) => {
        button.addEventListener('click', () => {
            const wanted = button.classList.contains('on') ? 'none' : button.dataset.reaction;
            postJSON(`/api/movie/${movieId}/reaction`, { value: wanted })
                .then((data) => {
                    reactionButtons.forEach((b) => {
                        const on = b.dataset.reaction === data.reaction;
                        b.classList.toggle('on', on);
                        b.setAttribute('aria-pressed', String(on));
                    });
                    toast(
                        t(
                            data.reaction === 'like'
                                ? 'liked'
                                : data.reaction === 'dislike'
                                  ? 'disliked'
                                  : 'reactionCleared',
                        ),
                    );
                })
                .catch(() => toast(t('saveFailed')));
        });
    });

    // Star rating
    const starButtons = watchRoot.querySelectorAll('[data-stars]');
    const starsLabel = document.getElementById('stars-label');
    starButtons.forEach((button) => {
        button.addEventListener('click', () => {
            const current = watchRoot.querySelectorAll('[data-stars].on').length;
            const stars = Number(button.dataset.stars) === current ? 0 : Number(button.dataset.stars);
            postJSON(`/api/movie/${movieId}/rating`, { stars })
                .then((data) => {
                    starButtons.forEach((b) =>
                        b.classList.toggle('on', Number(b.dataset.stars) <= data.stars),
                    );
                    starsLabel.textContent = data.stars ? `${data.stars}/5` : t('rateLabel');
                    toast(data.stars ? t('rated', data.stars) : t('ratingCleared'));
                })
                .catch(() => toast(t('saveFailed')));
        });
    });

    // Watch later
    const laterButton = document.getElementById('watch-later');
    if (laterButton) {
        laterButton.addEventListener('click', () => {
            const saved = !laterButton.classList.contains('on');
            postJSON(`/api/movie/${movieId}/watch-later`, { saved })
                .then((data) => {
                    laterButton.classList.toggle('on', data.saved);
                    laterButton.setAttribute('aria-pressed', String(data.saved));
                    laterButton.querySelector('span').textContent = t(data.saved ? 'saved' : 'watchLater');
                    toast(t(data.saved ? 'addedLater' : 'removedLater'));
                })
                .catch(() => toast(t('saveFailed')));
        });
    }

    // Share: copy the link
    const shareButton = document.getElementById('share');
    if (shareButton) {
        shareButton.addEventListener('click', () => {
            const url = window.location.href;
            (navigator.clipboard ? navigator.clipboard.writeText(url) : Promise.reject())
                .then(() => toast(t('copied')))
                .catch(() => toast(url));
        });
    }

    // ---------- Real watch time via the YouTube IFrame API ----------
    // Time only counts while the video is PLAYING; sent periodically and when leaving the page.
    let watchId = null;
    let playedSeconds = 0;
    let playingSince = null;
    let lastSent = -1;

    const watchReady = postJSON('/api/watch', { movieId })
        .then((data) => {
            watchId = data.watchId;
        })
        .catch(() => {
            /* not logged in or offline: skip tracking */
        });

    function currentSeconds() {
        return Math.floor(playedSeconds + (playingSince ? (Date.now() - playingSince) / 1000 : 0));
    }

    function sendProgress(final) {
        const seconds = currentSeconds();
        if (watchId === null || seconds === lastSent) return;
        lastSent = seconds;
        const url = `/api/watch/${watchId}`;
        const body = JSON.stringify({ seconds });
        if (final && navigator.sendBeacon) {
            navigator.sendBeacon(url, new Blob([body], { type: 'application/json' }));
        } else {
            postJSON(url, { seconds }, final).catch(() => {});
        }
    }

    setInterval(() => {
        if (playingSince) sendProgress(false);
    }, 15000);
    document.addEventListener('visibilitychange', () => {
        if (document.visibilityState === 'hidden') sendProgress(true);
    });
    window.addEventListener('pagehide', () => sendProgress(true));

    window.onYouTubeIframeAPIReady = function () {
        // eslint-disable-next-line no-undef
        new YT.Player('player', {
            videoId,
            playerVars: {
                rel: 0,
                modestbranding: 1,
                playsinline: 1,
                hl: document.documentElement.lang || 'vi',
            },
            events: {
                onStateChange: (event) => {
                    // eslint-disable-next-line no-undef
                    if (event.data === YT.PlayerState.PLAYING) {
                        if (!playingSince) playingSince = Date.now();
                    } else if (playingSince) {
                        playedSeconds += (Date.now() - playingSince) / 1000;
                        playingSince = null;
                        watchReady.then(() => sendProgress(false));
                    }
                },
            },
        });
    };
})();
