/* Shared 5-mode Eye-Comfort Theme Controller for DE Coach Portal & Tabs */
(function () {
  'use strict';

  var STORAGE_KEY = 'videos1_portal_theme_v1';
  var VALID_THEMES = [
    {
      id: 'default',
      label: 'الافتراضي',
      desc: 'المظهر الأصلي الواضح',
      swatches: ['#f8fafc', '#ffffff', '#0f172a']
    },
    {
      id: 'warm-paper',
      label: 'ورقي دافئ',
      desc: 'ورق كيندل مريح بلا وهج',
      swatches: ['#eee3cc', '#faf3e3', '#2e2318']
    },
    {
      id: 'soft-dark',
      label: 'داكن ناعم',
      desc: 'أردوازي هادئ منخفض السطوع',
      swatches: ['#151b26', '#1d2432', '#e2e8f0']
    },
    {
      id: 'warm-night',
      label: 'ليلي دافئ',
      desc: 'إضاءة ليلية بأقل ضوء أزرق',
      swatches: ['#191410', '#231c16', '#efe2cf']
    },
    {
      id: 'eink',
      label: 'حبر إلكتروني هادي',
      desc: 'مونوكروم هادئ مع إبراز ذكي',
      swatches: ['#e2e0d8', '#f0eee8', '#242320']
    }
  ];

  var THEME_IDS = {};
  for (var i = 0; i < VALID_THEMES.length; i++) {
    THEME_IDS[VALID_THEMES[i].id] = true;
  }

  function normalizeTheme(themeId) {
    if (typeof themeId === 'string' && THEME_IDS[themeId]) {
      return themeId;
    }
    return 'default';
  }

  function readStoredTheme() {
    try {
      return normalizeTheme(window.localStorage.getItem(STORAGE_KEY));
    } catch (_) {
      return 'default';
    }
  }

  function applyTheme(themeId, persist) {
    var clean = normalizeTheme(themeId);
    try {
      document.documentElement.setAttribute('data-portal-theme', clean);
    } catch (_) {}
    if (persist) {
      try {
        window.localStorage.setItem(STORAGE_KEY, clean);
      } catch (_) {}
    }
    try {
      window.dispatchEvent(new CustomEvent('portal-theme-changed', { detail: { theme: clean } }));
    } catch (_) {}
    return clean;
  }

  // Apply immediately on parse to avoid flash of wrong theme
  var initialTheme = readStoredTheme();
  applyTheme(initialTheme, false);

  // Sync live when portal broadcasts or another tab changes localStorage
  window.addEventListener('message', function (ev) {
    try {
      if (ev.origin && ev.origin !== window.location.origin) return;
      if (ev.data && ev.data.type === 'portal-theme') {
        applyTheme(ev.data.theme, true);
      }
    } catch (_) {}
  });

  window.addEventListener('storage', function (ev) {
    if (ev && ev.key === STORAGE_KEY) {
      applyTheme(ev.newValue, false);
    }
  });

  window.__videos1Theme = {
    STORAGE_KEY: STORAGE_KEY,
    THEMES: VALID_THEMES,
    normalizeTheme: normalizeTheme,
    getTheme: function () {
      return normalizeTheme(document.documentElement.getAttribute('data-portal-theme') || readStoredTheme());
    },
    applyTheme: applyTheme
  };
})();
