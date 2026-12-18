// Regression tests for projects.ts storage hardening.
// Run: npx tsx --test src/lib/__tests__/projects.test.ts
import { test } from 'node:test';
import assert from 'node:assert/strict';

const store = new Map<string, string>();
(globalThis as any).localStorage = {
  getItem: (k: string) => store.get(k) ?? null,
  setItem: (k: string, v: string) => store.set(k, v),
};
(globalThis as any).window = {
  dispatchEvent: () => true,
  addEventListener: () => {},
  removeEventListener: () => {},
};

const { loadProjects, addProject, sanitizeProject, MAX_PROJECTS } =
  await import('../projects');

test('poisoned storage cannot crash rendering or hang the menu', () => {
  store.set(
    'vidgen-projects',
    JSON.stringify([
      { prompt: { evil: 1 }, duration: null, createdAt: 'x' },
      { prompt: 'ok', duration: 99999, createdAt: Date.now() },
      { prompt: 'snap', duration: 37, createdAt: -5 },
      ...Array.from({ length: 5000 }, (_, i) => ({
        prompt: 'p' + i,
        duration: 30,
        createdAt: i + 1,
      })),
    ])
  );
  const list = loadProjects();
  assert.equal(list.length, MAX_PROJECTS);
  assert.equal(list[0].prompt, 'ok');
  assert.equal(list[0].duration, 60);
  assert.equal(list[1].duration, 35);
  assert.ok(list.every((p) => typeof p.prompt === 'string'));
  assert.ok(list.every((p) => Number.isFinite(p.duration)));
  assert.ok(
    list.every((p) => !Number.isNaN(new Date(p.createdAt).getTime()))
  );
});

test('NaN duration is stored as a sane default, never null', () => {
  store.clear();
  assert.equal(addProject('nan test', NaN), true);
  const raw = JSON.parse(store.get('vidgen-projects')!);
  assert.equal(raw[0].duration, 30);
});

test('empty prompt is refused; huge prompt is capped', () => {
  assert.equal(sanitizeProject({ prompt: '   ', duration: 30 }), null);
  const p = sanitizeProject({ prompt: 'x'.repeat(100000), duration: 30 });
  assert.equal(p!.prompt.length, 2000);
});

test('corrupt JSON and non-array storage load as empty', () => {
  store.set('vidgen-projects', '{not json');
  assert.deepEqual(loadProjects(), []);
  store.set('vidgen-projects', '{"a":1}');
  assert.deepEqual(loadProjects(), []);
});
