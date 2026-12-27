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

    if (!resp.ok) {
      return NextResponse.json(
        {
          warning: `ESMFold upstream returned HTTP ${resp.status}. Continuing with ESM-2 650M knot classification only.`,
          pdb: null,
        },
        { status: 200 }
      );
    }

    const text = await resp.text();
    return new NextResponse(text, {
      status: 200,
      headers: { 'Content-Type': 'text/plain' },
    });
  } catch (err: any) {
    return NextResponse.json(
      {
        warning: err?.message || 'ESMFold unavailable. Continuing with knot classification only.',
        pdb: null,
      },
      { status: 200 }
    );
  }
}
