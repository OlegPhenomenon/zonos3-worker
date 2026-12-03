"""Live-manner bank voices (BANK) tell a funny story in every Zonos language (slim/voices/<code>/<Voice>.ogg),
plus Russian female candidates in both manners, live and calm (bank/candidates/ru/<Voice>__<manner>.ogg); a bank voice
that has a Russian live candidate reuses that clip for ru as is.

  GCP_CREDENTIALS=sa.json python3 bank/build_live.py

Speech and translation both go through Vertex AI with the service account. The manner is set by an audio profile in
the request text, the voice by prebuiltVoiceConfig. Idempotent: existing WAVs (bank/refs_live/, not committed) and
translations (bank/texts_live.json) are kept. Prints a summary: clips, failures, durations, Vertex requests."""
import base64, io, json, statistics, subprocess, threading, time, urllib.error, urllib.request, wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import google.auth.transport.requests

from build_bank import LANGS, ROOT, TEXT_MODEL, TTS_MODEL, creds

REPO = ROOT.parent
REFS = ROOT / 'refs_live'
BANK = ['Achird', 'Puck', 'Charon', 'Fenrir', 'Sadachbia', 'Umbriel', 'Orus', 'Zubenelgenubi',
        'Kore', 'Aoede', 'Despina', 'Zephyr', 'Leda', 'Autonoe', 'Laomedeia', 'Pulcherrima']
WOMEN = ['Leda', 'Zephyr', 'Laomedeia', 'Erinome', 'Achernar', 'Gacrux', 'Vindemiatrix', 'Sulafat', 'Callirrhoe']
MIN_S, MAX_S = 9.0, 30.0   # outside: cut off or read the profile aloud, retried
RU = ('Ой, слушайте, это вообще отдельная история! Короче, звонит мне вчера сосед и говорит: у тебя, кажется, кот на '
      'балконе застрял. А у меня нет кота! Понимаете? Нет у меня никакого кота! Выхожу на балкон, а там сидит такой '
      'рыжий, наглый, смотрит на меня, как будто это я у него в гостях. Ну всё, теперь у меня есть кот.')
SOURCE = ("Oh, listen, this is a whole other story! So, my neighbour calls me yesterday and says: I think your cat is "
          "stuck on the balcony. But I don't have a cat! You see? I don't have any cat at all! I go out on the balcony, "
          "and there's this ginger, cheeky one sitting there, looking at me as if I'm the one visiting him. Well, "
          "that's it, now I have a cat.")
PROFILES = {
    'live': ('A lively, warm person telling a funny story from their own life to friends, in natural conversational {}. '
             'Expressive, animated intonation that rises and falls, varied pace: speeds up when excited, pauses before '
             'the punchline, smiles and laughs a little through the words. Real, spontaneous speech, not a narrator, '
             'not an announcer, not reading. Clean close-mic studio recording, no music, no background.'),
    'calm': 'Clean studio recording. Natural native {} speech, steady pace, neutral delivery, no emotion.',
}
PROMPT = ('# AUDIO PROFILE\n{}\n\n## RULE\nSpeak only the text under TRANSCRIPT, word for word. '
          'Never read the profile or this rule.\n\n#### TRANSCRIPT\n{}')

lock = threading.Lock()
requests_sent = 0


def vertex(model, body):
    """POST generateContent on Vertex (global); 429/500/503 wait and retry."""
    global requests_sent
    url = (f'https://aiplatform.googleapis.com/v1/projects/{creds.project_id}/locations/global/publishers/google/'
           f'models/{model}:generateContent')
    for attempt in range(6):
        with lock:
            if not creds.valid:
                creds.refresh(google.auth.transport.requests.Request())
            token = creds.token
            requests_sent += 1
        req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                     headers={'Authorization': f'Bearer {token}', 'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 503) and attempt < 5:
                time.sleep(10 * (attempt + 1)); continue
            raise RuntimeError(f'HTTP {e.code}: {e.read().decode(errors="replace")[:300]}') from None


def translate(lang):
    out = vertex(TEXT_MODEL, {'contents': [{'role': 'user', 'parts': [{'text':
        f'Translate into natural, lively spoken {LANGS[lang]}, the way a person tells a funny story to friends. Keep it '
        f'the same length. Numbers as words, no abbreviations, no quotes, no comments. Output only the translation.'
        f'\n\n{SOURCE}'}]}]})
    return out['candidates'][0]['content']['parts'][0]['text'].strip()


def tts(text, voice):
    data = vertex(TTS_MODEL, {'contents': [{'role': 'user', 'parts': [{'text': text}]}], 'generationConfig': {
        'responseModalities': ['AUDIO'],
        'speechConfig': {'voiceConfig': {'prebuiltVoiceConfig': {'voiceName': voice}}}}})
    part = next(p['inlineData'] for p in reversed(data['candidates'][0]['content']['parts']) if 'inlineData' in p)
    pcm = base64.b64decode(part['data'])
    if pcm[:4] == b'RIFF':
        return pcm
    # audio/L16;rate=24000 or audio/L16;rate=24000; channels=1: raw 16-bit mono
    rate = int(part.get('mimeType', '').partition('rate=')[2].split(';')[0].strip() or 24000)
    out = io.BytesIO()
    with wave.open(out, 'wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate); w.writeframes(pcm)
    return out.getvalue()


def seconds(wav):
    with wave.open(io.BytesIO(wav)) as w:
        return w.getnframes() / w.getframerate()


def clip(lang, voice, manner, text, wav_path, ogg_path):
    """-> (name, seconds or None, reason). An OGG next to a kept WAV is left alone (re-encoding changes its bytes)."""
    name, new = f'{lang}/{voice}/{manner}', not wav_path.exists()
    if new:
        prompt, got = PROMPT.format(PROFILES[manner].format(LANGS[lang]), text), []
        for _ in range(3):
            try:
                wav = tts(prompt, voice)
            except RuntimeError as e:
                return name, None, str(e)
            got.append(f'{seconds(wav):.1f}s')
            if MIN_S <= seconds(wav) <= MAX_S:
                wav_path.parent.mkdir(parents=True, exist_ok=True)
                wav_path.write_bytes(wav)
                break
        else:
            return name, None, 'length out of 9-30 s in 3 tries: ' + ', '.join(got)
    if new or not ogg_path.exists():
        ogg_path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', str(wav_path), '-ac', '1', '-c:a', 'libopus',
                        '-b:a', '32k', str(ogg_path)], check=True)
    return name, seconds(wav_path.read_bytes()), 'new' if new else 'kept'


def main():
    texts_path = ROOT / 'texts_live.json'
    texts = json.loads(texts_path.read_text()) if texts_path.exists() else {}
    texts.update(ru=RU, en_us=SOURCE, en_gb=SOURCE)
    with ThreadPoolExecutor(4) as ex:
        missing = [lang for lang in LANGS if lang not in texts]
        texts.update(zip(missing, ex.map(translate, missing)))
    texts_path.write_text(json.dumps({k: texts[k] for k in LANGS}, ensure_ascii=False, indent=1) + '\n')
    calm = json.loads((ROOT / 'texts.json').read_text())

    jobs = []
    for lang in LANGS:
        for v in BANK:
            wav, ogg = REFS / lang / f'{v}.wav', REPO / 'slim' / 'voices' / lang / f'{v}.ogg'
            cand = ROOT / 'candidates' / lang / f'{v}__live.ogg'
            if cand.exists():   # ru: reuse the candidate clip byte for byte instead of generating another take
                wav = REFS / 'candidates' / lang / f'{v}__live.wav'
                ogg.write_bytes(cand.read_bytes())
            jobs.append((lang, v, 'live', texts[lang], wav, ogg))
    jobs += [('ru', v, m, texts['ru'] if m == 'live' else calm['ru'], REFS / 'candidates' / 'ru' / f'{v}__{m}.wav',
              ROOT / 'candidates' / 'ru' / f'{v}__{m}.ogg') for v in WOMEN for m in PROFILES]
    done, failed = [], []
    with ThreadPoolExecutor(4) as ex:
        for name, secs, reason in ex.map(lambda j: clip(*j), jobs):
            print(name, f'{secs:.1f}s {reason}' if secs else 'FAILED ' + reason, flush=True)
            (done if secs else failed).append((name, secs if secs else reason))
    lengths = [s for _, s in done]
    print(f'\nclips {len(done)}/{len(jobs)}, failed {len(failed)}')
    for name, reason in failed:
        print(' ', name, reason)
    if lengths:
        print(f'seconds min {min(lengths):.1f} median {statistics.median(lengths):.1f} max {max(lengths):.1f}')
    print('vertex requests this run', requests_sent)


if __name__ == '__main__':
    main()
