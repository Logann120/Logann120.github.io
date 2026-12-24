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
  const mobile = matchMedia('(max-width:1020px)');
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
    const closeButton = dialog.querySelector('button');
    let origin = null;
    function showProject(card, from) {
      origin = from;
      const copy = document.querySelector(card.hash).cloneNode(true);
      copy.removeAttribute('id');
      copy.querySelector('h3').id = 'detail-heading';
      detail.replaceChildren(copy);
      dialog.showModal();
      detail.scrollTop = 0;
    }
    // Keep each case study shareable. Back and Forward follow the dialog state.
    function openLinkedProject() {
      const from = history.state?.project === location.hash ? history.state.origin : null;
      const trigger = cards[from?.index];
      const card = trigger?.hash === location.hash ? trigger : cards.find(c => c.hash === location.hash);
      if (!card) {
        if (dialog.open) dialog.close();
        const previous = origin;
        origin = null;
        // A reader may have scrolled far from the URL's section before opening a project.
        if (previous?.url === location.href) {
          requestAnimationFrame(() => {
            const link = cards[previous.index];
            if (!link || dialog.open || previous.url !== location.href) return;
            link.focus({preventScroll: true});
            if (previous.width === window.innerWidth) {
              window.scrollTo({top: previous.scrollY, behavior: 'instant'});
            } else {
              link.scrollIntoView({block: 'center', behavior: 'instant'});
            }
          });
        }
        return;
      }
      if (!dialog.open) card.focus({preventScroll: true});
      showProject(card, from);
    }
    cards.forEach((card, index) => {
      card.setAttribute('aria-haspopup', 'dialog');
      card.addEventListener('click', e => {
        if (e.ctrlKey || e.metaKey || e.shiftKey || e.altKey) return;
        e.preventDefault();
        // The Planner has separate links in Projects and Experience.
        const from = {index, url: location.href, scrollY: window.scrollY, width: window.innerWidth};
        history.pushState({project: card.hash, origin: from}, '', card.hash);
        showProject(card, from);
      });
    });
    dialog.addEventListener('close', () => {
      const card = cards.find(c => c.hash === location.hash);
      if (dialog.open || !card) return;
      if (history.state?.project === location.hash) history.back();
      else {
        history.replaceState(null, '', '#projects');
        card.focus({preventScroll: true});
        card.scrollIntoView({block: 'center', behavior: 'instant'});
      }
    });
    closeButton.addEventListener('click', () => dialog.close());
    dialog.addEventListener('click', e => {
      if (e.target !== dialog) return;
      const box = dialog.getBoundingClientRect();
      if (e.clientX < box.left || e.clientX > box.right || e.clientY < box.top || e.clientY > box.bottom) dialog.close();
    });
    window.addEventListener('hashchange',openLinkedProject);
    openLinkedProject();
    // Initial fragment navigation can move focus after showModal().
    window.addEventListener('pageshow', () => {
      requestAnimationFrame(() => {
        if (dialog.open && !dialog.contains(document.activeElement)) closeButton.focus();
      });
    });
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
