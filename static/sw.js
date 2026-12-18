// Minimal, stream-safe network-first Service Worker for DE Coach PWA.
// Never caches or buffers /api/*, /vocab/, /coach/, non-GET requests, or SSE streams.

self.addEventListener('install', (event) => {
  self.skipWaiting();
});

self.addEventListener('activate', (event) => {
  event.waitUntil(self.clients.claim());
});

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (!req || req.method !== 'GET') {
    return;
  }

  let url;
  try {
    url = new URL(req.url);
  } catch (_) {
    return;
  }

  if (url.origin !== self.location.origin) {
    return;
  }

  const accept = (req.headers && req.headers.get('accept')) || '';
  if (accept.includes('text/event-stream')) {
    return;
  }

  const p = url.pathname;
  if (
    p.startsWith('/api/') ||
    p.startsWith('/en/api/') ||
    p === '/vocab' ||
    p.startsWith('/vocab/') ||
    p === '/coach' ||
    p.startsWith('/coach/') ||
    p === '/sentences' ||
    p.startsWith('/sentences/') ||
    p === '/audio-trimmer' ||
    p.startsWith('/audio-trimmer/') ||
    p === '/reader' ||
    p.startsWith('/reader/') ||
    p === '/en/vocab' ||
    p.startsWith('/en/vocab/') ||
    p === '/en/coach' ||
    p.startsWith('/en/coach/')
  ) {
    return;
  }

  // Pure network pass-through (no Cache Storage) so updates always load immediately
  event.respondWith(fetch(req));
});
