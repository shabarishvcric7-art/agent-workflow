// Sets data-theme before first paint; mirrors ThemeService: the stored choice, else the system preference.
// A file rather than an inline script: the page's CSP allows same-origin scripts only.
(function () {
  var theme;
  try {
    theme = localStorage.getItem('ao-theme');
  } catch (e) {
    theme = null; // storage unavailable: fall through to the system preference
  }
  if (theme !== 'light' && theme !== 'dark') {
    theme = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
  }
  document.documentElement.setAttribute('data-theme', theme);
})();
