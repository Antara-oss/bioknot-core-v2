import { NextResponse } from 'next/server';

const REQUIRED_CLASSES = [
  '0_1 (Unknot)',
  '3_1 (Trefoil)',
  '4_1 (Fig-8)',
  '5_2 (Complex)',
] as const;

type ProbabilityMap = Record<(typeof REQUIRED_CLASSES)[number], number>;

function extractValidProbabilities(payload: unknown): ProbabilityMap | null {
  if (!payload || typeof payload !== 'object') return null;
  const record = payload as Record<string, unknown>;
  if ('error' in record) return null;

  const candidate =
    record.probabilities && typeof record.probabilities === 'object'
      ? (record.probabilities as Record<string, unknown>)
      : record;

  const out = {} as ProbabilityMap;
  for (const cls of REQUIRED_CLASSES) {
    const val = candidate[cls];
    if (typeof val !== 'number' || !Number.isFinite(val)) return null;
    out[cls] = val;
  }
  return out;
}

export async function POST(req: Request) {
  try {
    const body = await req.json().catch(() => null);
    const cleanSeq = typeof body?.sequence === 'string' ? body.sequence.trim() : '';
    if (!cleanSeq) {
      return NextResponse.json({ error: 'Empty sequence' }, { status: 400 });
    }

    const API_BASE = 'https://antara-oss-bioknot-core-api.hf.space';
    const headers: Record<string, string> = { 'Content-Type': 'application/json' };
    if (process.env.HF_TOKEN) {
      headers['Authorization'] = `Bearer ${process.env.HF_TOKEN}`;
    }

    const callResp = await fetch(`${API_BASE}/gradio_api/call/predict_knot`, {
      method: 'POST',
      headers,
      body: JSON.stringify({ data: [cleanSeq] }),
    });

    if (!callResp.ok) {
      return NextResponse.json(
        { error: `HF Space HTTP ${callResp.status}` },
        { status: 502 }
      );
    }

    const callJson = await callResp.json().catch(() => null);
    const eventId = typeof callJson?.event_id === 'string' ? callJson.event_id : '';
    if (!eventId) {
      return NextResponse.json(
        { error: 'HF Space did not return an event_id' },
        { status: 502 }
      );
    }

    const sseResp = await fetch(`${API_BASE}/gradio_api/call/predict_knot/${eventId}`, {
      headers: process.env.HF_TOKEN ? { Authorization: `Bearer ${process.env.HF_TOKEN}` } : {},
    });

    if (!sseResp.ok) {
      return NextResponse.json(
        { error: `HF Space SSE HTTP ${sseResp.status}` },
        { status: 502 }
      );
    }

    const sseText = await sseResp.text();

    if (sseText.includes('event: error')) {
      const errLine = sseText.split('\n').find((l) => l.startsWith('data:'));
      let errMsg = 'ZeroGPU execution failed';
      if (errLine) {
        const rawErr = errLine.slice(5).trim();
        try {
          const errObj = JSON.parse(rawErr);
          if (typeof errObj?.error === 'string' && errObj.error) errMsg = errObj.error;
          else if (rawErr) errMsg = rawErr;
        } catch {
          if (rawErr) errMsg = rawErr;
        }
      }
      const isRateLimit = /quota|rate limit|429|too many requests/i.test(errMsg);
      return NextResponse.json({ error: errMsg }, { status: isRateLimit ? 429 : 502 });
    }

    const dataLine = sseText.split('\n').find((l) => l.startsWith('data:') && l.includes('{'));
    if (!dataLine) {
      return NextResponse.json({ error: 'No probabilities returned by HF Space' }, { status: 502 });
    }

    let parsed: unknown;
    try {
      parsed = JSON.parse(dataLine.slice(5).trim());
    } catch {
      return NextResponse.json({ error: 'Malformed JSON from HF Space' }, { status: 502 });
    }

    const firstItem = Array.isArray(parsed) ? parsed[0] : parsed;
    const probabilities = extractValidProbabilities(firstItem);
    if (!probabilities) {
      return NextResponse.json(
        { error: 'Upstream returned an error or invalid probability distribution' },
        { status: 502 }
      );
    }

    return NextResponse.json({ probabilities }, { status: 200 });
  } catch (err: any) {
    return NextResponse.json({ error: err?.message || 'Prediction proxy failed' }, { status: 500 });
  }
}
