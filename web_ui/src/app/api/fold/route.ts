import { NextResponse } from 'next/server';

export async function POST(req: Request) {
  try {
    const contentType = req.headers.get('content-type') || '';
    let sequence = '';

    if (contentType.includes('application/json')) {
      const body = await req.json();
      sequence = body.sequence || '';
    } else {
      sequence = await req.text();
    }

    sequence = sequence.trim();
    if (!sequence) {
      return NextResponse.json({ error: 'Empty sequence' }, { status: 400 });
    }

    const resp = await fetch('https://api.esmatlas.com/foldSequence/v1/pdb/', {
      method: 'POST',
      headers: { 'Content-Type': 'text/plain' },
      body: sequence,
    });

    const text = await resp.text();
    return new NextResponse(text, {
      status: resp.status,
      headers: { 'Content-Type': 'text/plain' },
    });
  } catch (err: any) {
    return NextResponse.json(
      { error: err?.message || 'ESMFold proxy request failed' },
      { status: 500 }
    );
  }
}
