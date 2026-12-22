(() => {
  const header = document.querySelector('header');
  const menu = document.querySelector('.menu');
  const links = [...document.querySelectorAll('nav a')];
  const targets = links.map(link => document.querySelector(link.hash));
  const icon = (button, name) => button.querySelector('use').setAttribute('href', 'assets/visuals/icons.svg#' + name);
  function openMenu(open) {
    menu.setAttribute('aria-expanded', String(open));
    icon(menu, open ? 'close' : 'menu');
  }
  menu.hidden = false;
  // The button precedes the navigation in mobile keyboard order.
  const mobile = matchMedia('(max-width:760px)');
  function adapt() {
    openMenu(false);
    const nav = document.querySelector('nav');
    if (mobile.matches) menu.after(nav);
    else document.querySelector('.brand').after(nav);
  }
  adapt();
  mobile.addEventListener('change', adapt);
  menu.addEventListener('click', () => openMenu(menu.getAttribute('aria-expanded') === 'false'));
  document.addEventListener('click', e => {
    if (menu.getAttribute('aria-expanded') === 'true' && !menu.contains(e.target)) openMenu(false);
  });
  document.addEventListener('keydown', e => {
    if (e.key === 'Escape' && menu.getAttribute('aria-expanded') === 'true') {
      openMenu(false);
      menu.focus();
    }
  });
  header.addEventListener('focusout', e => {
    if (e.relatedTarget && !header.contains(e.relatedTarget)) openMenu(false);
  });
  function syncNav() {
    let active = -1;
    targets.forEach((section, i) => {
      if (section.getBoundingClientRect().top <= header.offsetHeight + 90) active = i;
    });
    if (window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 2) active = links.length - 1;
    links.forEach((link, i) => {
      if (i === active) link.setAttribute('aria-current', 'location');
      else link.removeAttribute('aria-current');
    });
  }
  window.addEventListener('scroll',syncNav,{passive:true});
  window.addEventListener('resize',syncNav);
  syncNav();

  // With JS disabled the same descriptions are ordinary, linkable articles.
  const dialog = document.querySelector('dialog');
  const detail = document.querySelector('#detail');
  if (typeof dialog.showModal === 'function') {
    const cases = document.querySelector('.case-studies');
    cases.hidden = true;
    const cards = [...document.querySelectorAll('[data-project]')];
    function showProject(card) {
      const copy = document.querySelector(card.hash).cloneNode(true);
      copy.removeAttribute('id');
      copy.querySelector('h3').id = 'detail-heading';
      detail.replaceChildren(copy);
      dialog.showModal();
      dialog.scrollTop = 0;
    }
    cards.forEach(card => {
      card.setAttribute('aria-haspopup','dialog');
      card.addEventListener('click', e => {
        if (e.ctrlKey || e.metaKey || e.shiftKey || e.altKey) return;
        e.preventDefault();
        showProject(card);
      });
    });
    function openLinkedProject() {
      const card = cards.find(c=>c.hash===location.hash);
      if (card) {
        history.replaceState(null, '', '#projects');
        card.focus();
        showProject(card);
      }
    }
    dialog.querySelector('button').addEventListener('click', () => dialog.close());
    dialog.addEventListener('click', e => {
      if (e.target !== dialog) return;
      const box = dialog.getBoundingClientRect();
      if (e.clientX < box.left || e.clientX > box.right || e.clientY < box.top || e.clientY > box.bottom) dialog.close();
    });
    window.addEventListener('hashchange',openLinkedProject);
    openLinkedProject();
  }

  const copy = document.getElementById('copy');
  if (navigator.clipboard?.writeText) {
    copy.hidden = false;
    let reset;
    copy.addEventListener('click', async () => {
      const message = document.getElementById('copy-status');
      const email = copy.previousElementSibling;
      clearTimeout(reset);
      try {
        await navigator.clipboard.writeText(email.textContent.trim());
        icon(copy,'check');
        message.textContent = 'Email copied';
      } catch {
        const range = document.createRange();
        range.selectNodeContents(email);
        const selection = window.getSelection();
        selection.removeAllRanges();
        selection.addRange(range);
        message.textContent = 'Email selected. Use Copy to save it.';
      }
      reset = setTimeout(() => {
        message.textContent = '';
        icon(copy,'copy');
      }, 3000);
    });
  }
})();
