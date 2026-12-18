// The visitor's own projects: every video they ask Vidgin to make is kept
// here, in their browser only (localStorage). Shared by the generator card
// (which adds a project) and the top-bar menu (which lists them).

export interface Project {
  prompt: string;
  duration: number;
  createdAt: number;
}

const KEY = 'vidgen-projects';
const EVENT = 'vidgen-projects-changed';

export const MAX_PROJECTS = 50;
export const MAX_PROMPT_CHARS = 2000;

// localStorage is untrusted input (older app versions, manual
// edits, other code on the origin): a non-string prompt crashed
// React rendering, a null/NaN duration broke the slider, a bad
// date showed "Invalid Date", and an oversized list could hang
// the menu. Every entry is validated before it reaches the UI.
export function sanitizeProject(raw: unknown): Project | null {
  if (!raw || typeof raw !== 'object') return null;
  const r = raw as Record<string, unknown>;
  if (typeof r.prompt !== 'string' || !r.prompt.trim()) return null;
  const duration =
    typeof r.duration === 'number' && Number.isFinite(r.duration)
      ? Math.min(60, Math.max(5, Math.round(r.duration / 5) * 5))
      : 30;
  const createdAt =
    typeof r.createdAt === 'number' &&
    Number.isFinite(r.createdAt) &&
    r.createdAt > 0
      ? r.createdAt
      : Date.now();
  return {
    prompt: r.prompt.slice(0, MAX_PROMPT_CHARS),
    duration,
    createdAt,
  };
}

export function loadProjects(): Project[] {
  try {
    const raw = localStorage.getItem(KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed
      .map(sanitizeProject)
      .filter((p): p is Project => p !== null)
      .slice(0, MAX_PROJECTS);
  } catch {
    return [];
  }
}

/** Returns false when the project could not be saved. */
export function addProject(prompt: string, duration: number): boolean {
  const project = sanitizeProject({
    prompt,
    duration,
    createdAt: Date.now(),
  });
  if (!project) return false;
  const list = loadProjects();
  list.unshift(project);
  let saved = true;
  try {
    localStorage.setItem(
      KEY,
      JSON.stringify(list.slice(0, MAX_PROJECTS))
    );
  } catch {
    // Storage full or blocked — tell the caller instead of
    // silently pretending the project was kept.
    saved = false;
  }
  window.dispatchEvent(new Event(EVENT));
  return saved;
}

export function subscribeProjects(onChange: () => void): () => void {
  const handler = () => onChange();
  window.addEventListener(EVENT, handler);
  window.addEventListener('storage', handler);
  return () => {
    window.removeEventListener(EVENT, handler);
    window.removeEventListener('storage', handler);
  };
}

// "Use this project again": the menu asks, the generator card listens and
// loads the project's prompt + duration back into the box.
const REUSE_EVENT = 'vidgen-project-reuse';

export function requestReuseProject(project: Project): void {
  window.dispatchEvent(new CustomEvent<Project>(REUSE_EVENT, { detail: project }));
}

export function subscribeProjectReuse(onReuse: (project: Project) => void): () => void {
  const handler = (e: Event) => {
    const project = sanitizeProject(
      (e as CustomEvent<unknown>).detail
    );
    if (project) onReuse(project);
  };
  window.addEventListener(REUSE_EVENT, handler);
  return () => window.removeEventListener(REUSE_EVENT, handler);
}
