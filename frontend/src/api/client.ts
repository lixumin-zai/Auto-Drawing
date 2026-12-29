import type { DrawDocument, HealthResponse, PresetsResponse, RenderResponse, StreamEvent } from '../types/draw';

const API_BASE = '/api';

async function jsonReq<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(`${API_BASE}${url}`, {
    headers: { 'Content-Type': 'application/json', ...(init?.headers || {}) },
    ...init,
  });
  if (!resp.ok) {
    const txt = await resp.text();
    throw new Error(`HTTP ${resp.status}: ${txt}`);
  }
  return resp.json() as Promise<T>;
}

export const api = {
  health: () => jsonReq<HealthResponse>('/health'),
  presets: () => jsonReq<PresetsResponse>('/presets'),
  loadDemo: (
    demoId: 'exam_answer_and_grade' | 'text_formula_note' | 'query_synth_dataset',
    complexity: 'simple' | 'standard' | 'rich' = 'standard',
  ) => jsonReq<RenderResponse>(`/draw/demo/${demoId}?complexity=${complexity}`),

  renderDocument: (document: DrawDocument, baseImage?: string | null, signal?: AbortSignal) =>
    jsonReq<RenderResponse>('/draw/render', {
      method: 'POST',
      body: JSON.stringify({ document, base_image: baseImage || null, include_layer_masks: false }),
      signal,
    }),

  analyzeZones: (baseImage: string, bboxNorm?: number[]) =>
    jsonReq<{ zone_count: number; zones: Array<{ zone_type: string; bbox_norm: number[]; confidence: number }>; preview_image: string }>(
      '/draw/analyze-zones',
      {
        method: 'POST',
        body: JSON.stringify({ base_image: baseImage, bbox_norm: bboxNorm || null }),
      },
    ),

  exportZip: async (document: DrawDocument, baseImage?: string | null): Promise<Blob> => {
    const resp = await fetch(`${API_BASE}/draw/export-zip`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ document, base_image: baseImage || null }),
    });
    if (!resp.ok) {
      throw new Error(`Export failed (${resp.status})`);
    }
    return resp.blob();
  },

  streamHarness: async (
    payload: {
      instruction: string;
      mode: string;
      base_image?: string | null;
      document?: DrawDocument | null;
      max_turns?: number;
      max_cost_cny?: number;
    },
    onEvent: (ev: StreamEvent) => void,
    signal?: AbortSignal,
  ): Promise<void> => {
    const resp = await fetch(`${API_BASE}/harness/auto-draw/stream`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      signal,
    });
    if (!resp.ok || !resp.body) {
      const txt = await resp.text();
      throw new Error(`Harness stream error (${resp.status}): ${txt}`);
    }
    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buf = '';
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const lines = buf.split('\n');
      buf = lines.pop() || '';
      for (const line of lines) {
        const trimmed = line.trim();
        if (!trimmed) continue;
        try {
          onEvent(JSON.parse(trimmed) as StreamEvent);
        } catch {
          // ignore malformed partial line
        }
      }
    }
    if (buf.trim()) {
      try {
        onEvent(JSON.parse(buf.trim()) as StreamEvent);
      } catch {
        // ignore
      }
    }
  },
};
