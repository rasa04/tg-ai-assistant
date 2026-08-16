// Один UI на оба артефакта. На маке страницу отдаёт сам бэкенд (тогда токен
// приходит в хэше), на телефоне она лежит в бандле Capacitor и адрес с токеном
// владелец вводит один раз.
const view = document.getElementById('view');
const titleEl = document.getElementById('title');
const statusEl = document.getElementById('status');
const backEl = document.getElementById('back');

const hash = new URLSearchParams(location.hash.slice(1));
const desktop = Boolean(hash.get('t'));
let cfg = desktop
  ? { base: location.origin, token: hash.get('t') }
  : { base: localStorage.getItem('base') || '', token: localStorage.getItem('token') || '' };
// Токен не должен остаться в адресной строке окна.
if (desktop) history.replaceState(null, '', location.pathname);

const el = (tag, cls, text) => {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  // Текст сессий — чужой; только textContent, никакого innerHTML.
  if (text != null) node.textContent = text;
  return node;
};
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const status = (text, bad) => {
  statusEl.textContent = text;
  statusEl.classList.toggle('err', Boolean(bad));
};

async function api(pathname, body) {
  const res = await fetch(cfg.base + pathname, {
    method: body ? 'POST' : 'GET',
    headers: {
      Authorization: `Bearer ${cfg.token}`,
      ...(body ? { 'Content-Type': 'application/json' } : {}),
    },
    body: body ? JSON.stringify(body) : undefined,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

// Смена экрана гасит поллинг предыдущего: генерация — единственный стоп-сигнал.
let gen = 0;
function screen(name) {
  gen += 1;
  view.replaceChildren();
  document.querySelector('form.send')?.remove();
  titleEl.textContent = name;
  status('');
}

function ago(ms) {
  const s = (Date.now() - ms) / 1000;
  if (!Number.isFinite(s) || s < 0) return '';
  if (s < 60) return `${Math.floor(s)}с назад`;
  if (s < 3600) return `${Math.floor(s / 60)}мин назад`;
  if (s < 86400) return `${Math.floor(s / 3600)}ч назад`;
  return `${Math.floor(s / 86400)}д назад`;
}

// ─── экран настройки (телефон) ──────────────────────────────────────────────

function setupScreen(error) {
  screen('Подключение');
  backEl.hidden = true;
  const form = el('form');
  const base = el('input');
  base.placeholder = 'http://192.168.0.10:7654';
  base.value = cfg.base;
  const token = el('input');
  token.placeholder = 'токен из окна на маке';
  token.value = cfg.token;
  const save = el('button', null, 'Подключиться');

  const label = (text, input) => {
    const wrap = el('label', 'field', text);
    wrap.append(input);
    return wrap;
  };
  form.append(label('Адрес мака', base), label('Токен', token), save);
  if (error) form.append(el('p', 'err', error));
  form.onsubmit = async (e) => {
    e.preventDefault();
    save.disabled = true;
    const next = { base: base.value.trim().replace(/\/$/, ''), token: token.value.trim() };
    const old = cfg;
    cfg = next;
    try {
      await api('/api/pairing');
      localStorage.setItem('base', next.base);
      localStorage.setItem('token', next.token);
      listScreen();
    } catch (err) {
      cfg = old;
      save.disabled = false;
      setupScreen(String(err.message));
    }
  };
  view.append(form);
}

// ─── экран списка ───────────────────────────────────────────────────────────

async function listScreen() {
  screen('Сессии');
  const my = gen;
  backEl.hidden = true;
  const list = el('div');
  if (desktop) view.append(await pairingPanel());
  view.append(await lidPanel());
  view.append(list);

  while (gen === my) {
    try {
      const { sessions } = await api('/api/sessions');
      // Незапостимые вниз и приглушённо — кнопка, которая всё равно не сработает,
      // хуже отсутствующей.
      sessions.sort((a, b) => Number(b.messageable) - Number(a.messageable));
      list.replaceChildren(...sessions.map(sessionRow));
      status(`${sessions.length} сессий`);
    } catch (err) {
      status(String(err.message), true);
      if (String(err.message).includes('токен')) return setupScreen('Токен не подошёл');
    }
    await sleep(5000);
  }
}

function sessionRow(session) {
  const row = el('button', `row${session.messageable ? '' : ' mute'}`);
  row.append(el('div', 'name', session.name));
  const meta = el('div', 'meta');
  meta.append(
    el('span', null, `${session.project} · `),
    el('span', session.status === 'busy' ? 'busy' : session.status === 'blocked' ? 'blocked' : null, session.status),
    el('span', null, ` · ${ago(session.updatedAt)}${session.messageable ? '' : ' · только чтение'}`),
  );
  row.append(meta);
  row.onclick = () => chatScreen(session);
  return row;
}

// Тумблер и на маке, и на телефоне: включать надо перед тем, как закрыть крышку,
// а мак в этот момент уже закрывают — то есть с телефона это нужнее.
async function lidPanel() {
  const panel = el('div', 'panel');
  const draw = (on) => {
    panel.replaceChildren();
    panel.append(el('div', null,
      on === null ? 'Сон по крышке: состояние не читается'
        : on ? 'Крышку можно закрывать — мак не заснёт'
          : 'Мак заснёт при закрытии крышки'));
    const toggle = el('button', null, on ? 'Дать заснуть' : 'Не спать с закрытой крышкой');
    toggle.onclick = async () => {
      toggle.disabled = true;
      try {
        draw((await api('/api/lid', { on: !on })).on);
      } catch (err) {
        panel.append(el('p', 'err', String(err.message)));
        toggle.disabled = false;
      }
    };
    panel.append(toggle);
    if (on) panel.append(el('div', 'meta', 'После перезагрузки мака включать заново.'));
  };
  try {
    draw((await api('/api/lid')).on);
  } catch (err) {
    panel.append(el('p', 'err', String(err.message)));
  }
  return panel;
}

async function pairingPanel() {
  const panel = el('div', 'panel');
  const draw = (info) => {
    panel.replaceChildren();
    panel.append(el('div', null, info.lan ? 'Телефон может подключаться:' : 'Доступ по сети выключен'));
    if (info.lan) {
      panel.append(el('code', null, info.url), el('code', null, info.token));
      panel.append(
        el('div', 'warn', `Сеть: ${info.network || 'неизвестна'}. Только доверенная домашняя сеть — трафик открытый.`),
      );
    } else {
      panel.append(el('div', 'meta', `Адрес в локалке: ${info.candidate || 'нет сети'}`));
    }
    const toggle = el('button', null, info.lan ? 'Выключить доступ по сети' : 'Включить доступ по сети');
    toggle.onclick = async () => {
      toggle.disabled = true;
      try {
        await api('/api/lan', { enable: !info.lan });
        draw(await api('/api/pairing'));
      } catch (err) {
        panel.append(el('p', 'err', String(err.message)));
        toggle.disabled = false;
      }
    };
    const reissue = el('button', null, 'Перевыпустить токен');
    reissue.onclick = async () => {
      const { token } = await api('/api/token', {});
      cfg.token = token;
      draw(await api('/api/pairing'));
    };
    panel.append(toggle, reissue);
  };
  try {
    draw(await api('/api/pairing'));
  } catch (err) {
    panel.append(el('p', 'err', String(err.message)));
  }
  return panel;
}

// ─── экран сессии ───────────────────────────────────────────────────────────

async function chatScreen(session) {
  screen(session.name);
  const my = gen;
  backEl.hidden = false;
  backEl.onclick = () => listScreen();

  const feed = el('div');
  view.append(feed);
  const form = el('form', 'send');
  const input = el('textarea');
  input.placeholder = session.messageable ? 'Сообщение…' : 'В эту сессию писать нельзя';
  input.disabled = !session.messageable;
  const send = el('button', null, '→');
  send.disabled = !session.messageable;
  form.append(input, send);
  document.body.append(form);

  let offset = 0;
  let pending = null; // msgId нашей доставки, пока сервер её не увидел
  const bottom = () => view.scrollTo(0, view.scrollHeight);

  const append = (role, text) => {
    const last = feed.lastElementChild;
    // Ответ приходит кусками — доклеиваем в тот же пузырь, а не плодим новые.
    if (role === 'assistant' && last?.classList.contains('assistant') && last.dataset.live) {
      last.textContent += `\n${text}`;
    } else {
      const node = el('div', `turn ${role}`, text);
      if (role === 'assistant') node.dataset.live = '1';
      feed.append(node);
    }
    bottom();
  };

  try {
    const history = await api(`/api/history?sessionId=${session.sessionId}`);
    if (gen !== my) return;
    offset = history.nextOffset;
    for (const turn of history.turns) feed.append(el('div', `turn ${turn.role}`, turn.text));
    bottom();
  } catch (err) {
    status(String(err.message), true);
  }

  form.onsubmit = async (e) => {
    e.preventDefault();
    const text = input.value.trim();
    if (!text) return;
    send.disabled = true;
    try {
      const res = await api('/api/send', { sessionId: session.sessionId, text });
      input.value = '';
      append('user', text);
      // Офсет от сервера: он снят до реле, свой был бы уже поздним.
      offset = res.offset;
      pending = res.msgId;
      for (const node of feed.children) delete node.dataset.live;
    } catch (err) {
      status(String(err.message), true);
    }
    send.disabled = false;
  };

  while (gen === my) {
    try {
      const q = new URLSearchParams({ sessionId: session.sessionId, from: String(offset) });
      if (pending) q.set('msgId', pending);
      const res = await api(`/api/messages?${q}`);
      if (gen !== my) return;
      offset = res.nextOffset;
      // Как только доставка найдена, msgId больше не шлём: он остался позади
      // офсета и в следующем куске его уже не будет.
      if (res.state !== 'queued') pending = null;
      if (res.text) append('assistant', res.text);
      status(res.state === 'queued' ? 'доставлено, сессия занята' : res.state === 'done' ? '' : 'отвечает…');
    } catch (err) {
      status(String(err.message), true);
    }
    await sleep(pending ? 5000 : 1500);
  }
}

if (cfg.base && cfg.token) listScreen();
else setupScreen();
