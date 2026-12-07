const root = document.documentElement;
const toggle = document.querySelector('.theme-toggle');
if (toggle) {
  const system = matchMedia('(prefers-color-scheme: dark)');
  const isDark = () => root.dataset.theme ? root.dataset.theme === 'dark' : system.matches;
  const sync = () => toggle.setAttribute('aria-pressed', String(isDark()));
  toggle.addEventListener('click', () => {
    root.dataset.theme = isDark() ? 'light' : 'dark';
    try { localStorage.setItem('theme', root.dataset.theme); } catch {}
    sync();
  });
  system.addEventListener('change', sync);
  sync();
  toggle.hidden = false;
}

const search = document.querySelector('#search');
if (search) {
  const input = search.querySelector('input');
  const status = search.querySelector('.search-status');
  const entries = Array.from(document.querySelectorAll('[data-search]'));
  const normalize = value => value.toLocaleLowerCase().normalize('NFKC');
  const update = () => {
    const terms = normalize(input.value).trim().split(/\s+/).filter(Boolean);
    let matches = 0;
    for (const entry of entries) {
      entry.hidden = !terms.every(term => normalize(entry.dataset.search).includes(term));
      if (!entry.hidden) matches++;
    }
    status.textContent = matches ? `${matches} ${matches === 1 ? 'post' : 'posts'}` : 'No matching posts.';
  };
  const focusSearch = () => {
    if (location.hash === '#search') input.focus();
  };
  search.hidden = false;
  input.addEventListener('input', update);
  window.addEventListener('hashchange', focusSearch);
  update();
  focusSearch();
}

for (const box of document.querySelectorAll('[data-authors-collapsible]')) {
  const shortEl = box.querySelector('.authors-short');
  const fullEl = box.querySelector('.authors-full');
  for (const btn of box.querySelectorAll('.authors-toggle')) {
    btn.addEventListener('click', () => {
      const expand = btn.getAttribute('aria-expanded') === 'false';
      shortEl.hidden = expand;
      fullEl.hidden = !expand;
    });
  }
}
