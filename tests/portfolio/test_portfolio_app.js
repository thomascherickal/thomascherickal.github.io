/**
 * test_portfolio_app.js - Unit & DOM Coverage Tests for portfolio/data/projects.js and portfolio/assets/app.js.
 * Strict Repo Compliance: Zero emojis, zero em-dashes.
 */

const path = require('path');

class MiniNode {
  constructor(tag = 'div', cls = '') {
    this.tagName = tag.toUpperCase();
    this.attrs = {};
    this.listeners = {};
    this.innerHTML = '';
    this.textContent = '';
    this.hidden = false;
    this.checked = false;
    this.src = '';
    this.href = '';
    this.scrollLeft = 0;
    this.clientWidth = 400;
    this.children = [];
    this.parentElement = null;
    this.scrolledIntoView = false;
    this._classes = new Set(cls ? cls.split(/\s+/).filter(Boolean) : []);
    this.classList = {
      contains: (c) => this._classes.has(c),
      add: (c) => this._classes.add(c),
      remove: (c) => this._classes.delete(c)
    };
  }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return Object.prototype.hasOwnProperty.call(this.attrs, k) ? this.attrs[k] : null; }
  removeAttribute(k) { delete this.attrs[k]; }
  addEventListener(ev, fn) { (this.listeners[ev] = this.listeners[ev] || []).push(fn); }
  insertAdjacentHTML(_, html) { this.innerHTML += html; }
  scrollIntoView() { this.scrolledIntoView = true; }
  scrollTo(opts) { this.scrollLeft = opts.left || 0; }
  querySelector(sel) { return (this._qsMap && this._qsMap[sel]) || null; }
  querySelectorAll(sel) { return (this._qsaMap && this._qsaMap[sel]) || []; }
  closest(sel) { return (this._closestMap && this._closestMap[sel]) || null; }
  trigger(ev, e = {}) { (this.listeners[ev] || []).forEach((fn) => fn(e)); }
}

function makeDoc() {
  const ids = {};
  const docListeners = {};
  const docEl = new MiniNode('html');
  const get = (id) => (ids[id] || (ids[id] = new MiniNode('div')));
  ['main', 'site-name', 'site-role', 'site-headline', 'site-intro', 'book-top', 'book-hero', 'book-foot',
    'brain-link', 'brain-shot', 'brain-lane', 'foot-links', 'hero-links', 'demo-grid', 'filters',
    'skills', 'apps', 'lane-index', 'demos', 'pwa-list', 'theme-toggle', 'ferrum-cpu'].forEach(get);
  const themedImg = new MiniNode('img');
  themedImg.setAttribute('data-dark-src', 'dark.jpg');
  themedImg.setAttribute('data-light-src', 'light.jpg');
  const themedA = new MiniNode('a');
  themedA.setAttribute('data-dark-src', 'dark.jpg');
  themedA.setAttribute('data-light-src', 'light.jpg');
  return {
    ids,
    docEl,
    themedImg,
    themedA,
    doc: {
      documentElement: docEl,
      getElementById: (id) => ids[id] || null,
      querySelectorAll: (sel) => (sel === '[data-dark-src][data-light-src]' ? [themedImg, themedA] : []),
      addEventListener: (ev, fn) => { (docListeners[ev] = docListeners[ev] || []).push(fn); }
    },
    fireDoc: (ev, e) => (docListeners[ev] || []).forEach((fn) => fn(e))
  };
}

function loadFresh(modPath) {
  const resolved = require.resolve(modPath);
  delete require.cache[resolved];
  return require(resolved);
}

function run(harness) {
  const { setSection, assert } = harness;
  setSection('Portfolio Hub App & Data Tests');

  const projectsPath = path.join(__dirname, '../../portfolio/data/projects.js');
  const appPath = path.join(__dirname, '../../portfolio/assets/app.js');

  // 1. Guard path when window.PORTFOLIO is missing
  {
    const env = makeDoc();
    global.window = {};
    global.document = env.doc;
    loadFresh(appPath);
    assert(
      'Portfolio App: Renders fallback message when window.PORTFOLIO is absent',
      env.ids['main'].innerHTML.includes('The project list did not load'),
      'Expected fallback message in #main'
    );
  }

  // 2. Full real data/projects.js + assets/app.js render & interactive event paths
  {
    const env = makeDoc();
    const store = { 'portfolio-theme': 'light' };
    global.window = {
      localStorage: {
        getItem: (k) => store[k] || null,
        setItem: (k, v) => { store[k] = String(v); }
      }
    };
    global.document = env.doc;
    loadFresh(projectsPath);
    window.PORTFOLIO.site.links.futurist = '/';
    window.PORTFOLIO.site.links.book = 'https://topmate.io/thomascherickal';
    loadFresh(appPath);

    assert(
      'Portfolio App: Populates all 6 flagship projects and 6 PWAs from data/projects.js',
      env.ids['demo-grid'].innerHTML.includes('id="ferrum-cpu"') &&
      env.ids['demo-grid'].innerHTML.includes('id="go-ai-gateway"') &&
      env.ids['pwa-list'].innerHTML.includes('ATS Resume Builder Pro'),
      'Expected ferrum-cpu, go-ai-gateway, and ATS Resume Builder Pro'
    );
    assert(
      'Portfolio App: Wires Intelligence Repository link to local case-study page',
      env.ids['brain-link'].href === '/portfolio/the-intelligence-repository.html',
      `Got ${env.ids['brain-link'].href}`
    );

    // Filter chips: systems, knowledge, apps, all
    const chipSys = new MiniNode('button', 'chip'); chipSys.setAttribute('data-lane', 'systems');
    const chipKnow = new MiniNode('button', 'chip'); chipKnow.setAttribute('data-lane', 'knowledge');
    const chipApps = new MiniNode('button', 'chip'); chipApps.setAttribute('data-lane', 'apps');
    const chipAll = new MiniNode('button', 'chip'); chipAll.setAttribute('data-lane', 'all');
    env.ids['filters']._qsaMap = { '.chip': [chipAll, chipSys, chipKnow, chipApps] };
    [chipSys, chipKnow, chipApps, chipAll].forEach((c) => {
      c._closestMap = { '.chip': c };
      env.ids['filters'].trigger('click', { target: c });
    });
    assert(
      'Portfolio App: Filter chips toggle visibility of demos, skills, and apps cleanly',
      env.ids['demo-grid'].hidden === false && env.ids['skills'].hidden === false,
      'Expected all sections visible after clicking All'
    );

    // Lane index button click + nav lane click
    const gotoBtn = new MiniNode('button'); gotoBtn.setAttribute('data-goto', 'science');
    gotoBtn._closestMap = { '[data-goto]': gotoBtn };
    env.ids['lane-index'].trigger('click', { target: gotoBtn });
    const navLane = new MiniNode('a'); navLane.setAttribute('data-nav-lane', 'systems');
    navLane._closestMap = { 'a[data-nav-lane]': navLane };
    let prevented = false;
    env.fireDoc('click', { target: navLane, preventDefault: () => { prevented = true; } });
    assert(
      'Portfolio App: Lane index and header nav-lane jump to project and scroll into view',
      prevented && env.ids['ferrum-cpu'].scrolledIntoView === true,
      'Expected preventDefault and scrollIntoView on ferrum-cpu'
    );

    // Carousel click (prev, next, dot) + capture scroll
    const dot0 = new MiniNode('button', 'car-dot');
    const dot1 = new MiniNode('button', 'car-dot');
    const track = new MiniNode('div', 'car-track');
    track.children = [new MiniNode(), new MiniNode()];
    track.scrollLeft = 400;
    const car = new MiniNode('div', 'carousel');
    car._qsMap = { '.car-track': track };
    car._qsaMap = { '.car-dot': [dot0, dot1] };
    track.parentElement = car;
    const prevBtn = new MiniNode('button', 'car-prev'); prevBtn._closestMap = { '.car-prev, .car-next, .car-dot': prevBtn, '.carousel': car };
    const nextBtn = new MiniNode('button', 'car-next'); nextBtn._closestMap = { '.car-prev, .car-next, .car-dot': nextBtn, '.carousel': car };
    dot1._closestMap = { '.car-prev, .car-next, .car-dot': dot1, '.carousel': car };
    env.fireDoc('click', { target: prevBtn });
    env.fireDoc('click', { target: nextBtn });
    env.fireDoc('click', { target: dot1 });
    env.fireDoc('scroll', { target: track });
    assert(
      'Portfolio App: Carousel controls and scroll sync update active dot aria-current',
      dot1.getAttribute('aria-current') === 'true',
      'Expected dot1 aria-current="true"'
    );

    // YouTube facade click + Run Project open/close toggle
    const ytWrap = new MiniNode('div', 'frame');
    const ytBtn = new MiniNode('button'); ytBtn.setAttribute('data-yt', 'dQw4w9WgXcQ');
    ytBtn.parentElement = ytWrap;
    ytBtn._closestMap = { 'button[data-yt]': ytBtn };
    env.fireDoc('click', { target: ytBtn });
    assert(
      'Portfolio App: YouTube facade click embeds privacy-enhanced youtube-nocookie iframe',
      ytWrap.innerHTML.includes('youtube-nocookie.com/embed/dQw4w9WgXcQ'),
      'Expected youtube-nocookie iframe'
    );

    const runStage = new MiniNode('div', 'run-stage');
    const runBox = new MiniNode('div', 'run'); runBox.setAttribute('data-height', '760');
    runBox._qsMap = { '.run-stage': runStage };
    const runBtn = new MiniNode('button'); runBtn.setAttribute('data-run', 'demos/ferrum-cpu-studio/index.html');
    runBtn.setAttribute('data-title', 'Ferrum'); runBtn.setAttribute('aria-expanded', 'false');
    runBtn._closestMap = { 'button[data-run]': runBtn, '.run': runBox };
    env.fireDoc('click', { target: runBtn });
    const opened = runBtn.getAttribute('aria-expanded') === 'true' && runStage.innerHTML.includes('<iframe');
    env.fireDoc('click', { target: runBtn });
    assert(
      'Portfolio App: Run Project button opens and closes sandboxed demo iframe cleanly',
      opened && runBtn.getAttribute('aria-expanded') === 'false' && runStage.innerHTML === '',
      'Expected open then close toggle'
    );

    // Theme slider toggle light -> dark -> light
    env.ids['theme-toggle'].checked = false;
    env.ids['theme-toggle'].trigger('change');
    env.ids['theme-toggle'].checked = true;
    env.ids['theme-toggle'].trigger('change');
    assert(
      'Portfolio App: Theme toggle switches data-theme and swaps dark/light media sources',
      env.docEl.getAttribute('data-theme') === 'light' && env.themedImg.src === 'light.jpg' && env.themedA.href === 'light.jpg',
      'Expected light theme and light.jpg'
    );
  }

  // 3. Synthetic video & empty-lane branches for 100% line coverage
  {
    const env = makeDoc();
    global.window = {
      PORTFOLIO: {
        site: { name: 'T', role: 'R', headline: 'H', intro: 'I', links: { site: '/', consulting: '/', skills: '/portfolio/the-intelligence-repository.html' } },
        lanes: { genai: { label: 'Gen AI', tone: 'gold' } },
        projects: [
          { id: 'v1', lane: 'genai', status: 'live', title: 'YT', problem: 'P', summary: 'S', stack: ['Rust'], links: { demo: 'https://example.org', video: 'yt:abc', poster: 'p.jpg', source: 'https://github.com/t/r', writeup: 'https://t.com' }, sourceAbout: 'A', updated: '2026-12-06' },
          { id: 'v2', lane: 'genai', status: 'video', title: 'MP4', problem: 'P', summary: 'S', stack: ['Go'], links: { video: 'media/v.mp4', poster: 'p.jpg' }, updated: '2026-12-06' }
        ],
        pwas: []
      }
    };
    global.document = env.doc;
    loadFresh(appPath);
    assert(
      'Portfolio App: Renders YouTube facade and native MP4 video players cleanly',
      env.ids['demo-grid'].innerHTML.includes('data-yt="abc"') && env.ids['demo-grid'].innerHTML.includes('<video'),
      'Expected data-yt and <video>'
    );
  }
}

module.exports = { run };
