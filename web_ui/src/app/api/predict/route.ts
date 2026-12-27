import { NextResponse } from 'next/server';

export async function POST(req: Request) {
  try {
    const { sequence } = await req.json();
    const cleanSeq = (sequence || '').trim();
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
        { status: callResp.status }
      );
    }

    const { event_id } = await callResp.json();
    const sseResp = await fetch(`${API_BASE}/gradio_api/call/predict_knot/${event_id}`, {
      headers: process.env.HF_TOKEN ? { Authorization: `Bearer ${process.env.HF_TOKEN}` } : {},
    });
    const sseText = await sseResp.text();

    if (sseText.includes('event: error')) {
      const errLine = sseText.split('\n').find((l) => l.startsWith('data:'));
      const errObj = errLine ? JSON.parse(errLine.slice(5).trim()) : {};
      return NextResponse.json(
        { error: errObj.error || 'ZeroGPU execution failed' },
        { status: 429 }
      );
    }

    const dataLine = sseText.split('\n').find((l) => l.startsWith('data:') && l.includes('{'));
    if (!dataLine) {
      return NextResponse.json({ error: 'No probabilities returned by HF Space' }, { status: 502 });
    }

    const parsed = JSON.parse(dataLine.slice(5).trim());
    return NextResponse.json({ probabilities: parsed?.[0] || {} });
  } catch (err: any) {
    return NextResponse.json({ error: err?.message || 'Prediction proxy failed' }, { status: 500 });
  }
}
