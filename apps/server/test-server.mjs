// node server/test-server.mjs — сервер не поднимается, проверяются разборщики.
// Строки взяты с живого транскрипта, не выдуманы.
import assert from 'node:assert/strict';
import { slug, clampFrom, completeLines, parseChunk, parseHistory, lanCandidate, findMsgId } from './server.mjs';

const MSG = 'ddca392b-8cd9-4abb-98cd-61e65ef4de8d';

const incoming = JSON.stringify({
  type: 'user',
  message: { role: 'user', content: 'Another Claude session sent a message:\n<cross-session-message>…' },
  isMeta: true,
  timestamp: '2026-08-16T18:05:38.581Z',
  origin: { kind: 'peer', msg_id: MSG, name: 'tmp-b3', body: 'RELAY-E2E: ответь одним словом ГОТОВО' },
  sessionId: '6e1d681e-faa7-4142-87ca-90fcd47b8da4',
});
const answer = JSON.stringify({
  type: 'assistant',
  message: { role: 'assistant', content: [{ type: 'text', text: 'ГОТОВО' }] },
  timestamp: '2026-08-16T18:05:41.467Z',
});
const finished = JSON.stringify({ type: 'system', subtype: 'turn_duration', durationMs: 2889 });
const thinking = JSON.stringify({ type: 'assistant', message: { content: [{ type: 'thinking', thinking: 'ммм' }] } });
const toolUse = JSON.stringify({ type: 'assistant', message: { content: [{ type: 'tool_use', name: 'Read' }] } });
const sidechain = JSON.stringify({ type: 'assistant', isSidechain: true, message: { content: [{ type: 'text', text: 'саб' }] } });
const queued = JSON.stringify({ type: 'queue-operation', op: 'enqueue', msg_id: MSG });

// slug: worktree с точкой и подчёркиванием
assert.equal(
  slug('/Users/a/lab/money_manager/.claude/worktrees/x'),
  '-Users-a-lab-money-manager--claude-worktrees-x',
);

// весь жизненный цикл доставки
assert.deepEqual(parseChunk([incoming, answer, finished, ''].join('\n'), MSG), {
  text: 'ГОТОВО',
  state: 'done',
  done: true,
});

// доставки в куске ещё нет — сообщение стоит в очереди, чужой ответ не наш
assert.deepEqual(parseChunk([answer, finished, ''].join('\n'), MSG), {
  text: '',
  state: 'queued',
  done: false,
});

// queue-operation с нашим id — не точка отсчёта: следом идёт хвост ПРЕДЫДУЩЕГО хода
assert.deepEqual(parseChunk([queued, answer, finished, ''].join('\n'), MSG), {
  text: '',
  state: 'queued',
  done: false,
});

// thinking, tool_use и саб-агенты в текст не идут
assert.deepEqual(parseChunk([incoming, thinking, toolUse, sidechain, ''].join('\n'), MSG), {
  text: '',
  state: 'answering',
  done: false,
});

// без msgId читаем всё новое
assert.equal(parseChunk([answer, ''].join('\n'), null).text, 'ГОТОВО');

// обрезанная последняя строка: не роняет и не сдвигает офсет за себя
const buf = Buffer.from([answer, '{"type":"assis'].join('\n'), 'utf8');
const cut = completeLines(buf);
assert.equal(cut.consumed, Buffer.byteLength(answer, 'utf8') + 1);
assert.equal(parseChunk(cut.text, null).text, 'ГОТОВО');
assert.deepEqual(completeLines(Buffer.from('{"type":"assis')), { text: '', consumed: 0 });

// from > size (сессию перезапустили через --resume) — читаем с нуля
assert.equal(clampFrom(27_597_781, 1_000), 0);
assert.equal(clampFrom(500, 1_000), 500);
assert.equal(clampFrom('nope', 1_000), 0);
assert.equal(clampFrom(-1, 1_000), 0);

// история: у user берём origin.body, а не обёртку
assert.deepEqual(parseHistory([incoming, answer, thinking, ''].join('\n')), [
  { role: 'user', text: 'RELAY-E2E: ответь одним словом ГОТОВО', ts: '2026-08-16T18:05:38.581Z' },
  { role: 'assistant', text: 'ГОТОВО', ts: '2026-08-16T18:05:41.467Z' },
]);

// msg_id: в сыром stdout реле он лежит внутри строки result, с экранированными
// кавычками — на этом первая версия и промахнулась мимо доставленного сообщения
assert.equal(
  findMsgId('{"subtype":"success","result":"```json\\n{\\"success\\":true,\\"msg_id\\":\\"1327f7b1-8eb2-4b6b-83b4-b351cbcdbada\\"}\\n```"}'),
  '1327f7b1-8eb2-4b6b-83b4-b351cbcdbada',
);
assert.equal(findMsgId(`{"msg_id": "${MSG}"}`), MSG);
assert.equal(findMsgId('{"result":"No agent named X is reachable"}'), null);

// выбор адреса: en0 вперёд, loopback и VPN мимо
assert.equal(
  lanCandidate({
    lo0: [{ family: 'IPv4', address: '127.0.0.1', internal: true }],
    utun3: [{ family: 'IPv4', address: '10.8.0.2', internal: false }],
    en0: [{ family: 'IPv4', address: '192.168.0.224', internal: false }],
  }).address,
  '192.168.0.224',
);
assert.equal(lanCandidate({ lo0: [{ family: 'IPv4', address: '127.0.0.1', internal: true }] }), null);

console.log('ok');
