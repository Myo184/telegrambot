"""Chinese dialogue SRT bot V3: primary transcription + selective vocal recovery.
Run in Colab with GPU. Local mode: python srt_bot_v3_smart.py --file input.mp3
Private configuration is embedded; do not share this file. Environment variables can override it.
"""
import os, sys, re, time, math, asyncio, subprocess, shutil, tempfile, wave, argparse
from dataclasses import dataclass
from pathlib import Path

API_ID = 39266853
API_HASH = '5ce25081895cf0d95f08382e8a8a1ebc'
BOT_TOKEN = '8462550170:AAEiJ998ntQNvUBTqfin82msFOrnveADyj8'

MAX_CHARS = 16
WINDOW = 25.0
CONTEXT = 2.0
GAP_SPLIT = 0.50
GAP_FILL_MIN = 1.20
MIN_ACTIVE_DB = -55.0
RECOVERY_PAD = 1.0
MAX_RECOVERY_WINDOW = 22.0
USE_DEMUCS = True
REFINE_TIMESTAMPS = True
SUB_OFFSET = 0.0
LANGUAGE = 'zh'
UPDATE_EVERY = 5
MODEL = None
DEVICE = None
BAD_PHRASES = ('created with free version', 'for non-commercial use', 'amara.org',
               'subtitles by', '字幕志愿者', '以下是普通话的对话')


def install_dependencies(bot=False):
    import importlib.util
    packages = [('stable_whisper','stable-ts'), ('numpy','numpy')]
    if USE_DEMUCS:
        packages.append(('demucs','demucs'))
    if bot:
        packages += [('pyrogram','pyrogram'), ('tgcrypto','tgcrypto'), ('nest_asyncio','nest_asyncio')]
    for module, package in packages:
        if importlib.util.find_spec(module) is None:
            subprocess.check_call([sys.executable, '-m', 'pip', 'install', package])
    if not shutil.which('ffmpeg'):
        raise RuntimeError('Install FFmpeg first (Colab: !apt-get -y install ffmpeg).')


def load_model():
    global MODEL, DEVICE
    import torch, stable_whisper
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Loading large-v3 on {DEVICE}...', flush=True)
    MODEL = stable_whisper.load_model('large-v3', device=DEVICE)


def convert(source, destination, rate, channels):
    subprocess.run(['ffmpeg','-nostdin','-y','-v','error','-i',str(source),'-vn',
                    '-map','0:a:0','-af','aresample=async=1:first_pts=0',
                    '-ar',str(rate),'-ac',str(channels),'-c:a','pcm_s16le',str(destination)], check=True)


def separate_batch(clips, directory):
    # One Demucs process for all suspect clips, not the entire movie.
    import torch
    if DEVICE == 'cuda':
        torch.cuda.empty_cache()
    subprocess.run([sys.executable,'-m','demucs','-n','htdemucs','--two-stems','vocals',
                    '-d',DEVICE,'--shifts','0','--out',str(directory),
                    *map(str,clips)],check=True)


def cut_stereo(source, destination, a, b):
    # Seek in PCM WAV: same clock as the first pass, no timestamp reset drift.
    with wave.open(str(source),'rb') as f:
        rate=f.getframerate(); start=min(f.getnframes(),round(a*rate))
        end=min(f.getnframes(),round(b*rate)); f.setpos(start)
        frames=f.readframes(max(0,end-start)); params=f.getparams()
    with wave.open(str(destination),'wb') as f:
        f.setparams(params); f.writeframes(frames)


def duration(path):
    with wave.open(str(path),'rb') as f:
        return f.getnframes()/f.getframerate()


def read_audio(path, a, b):
    import numpy as np
    with wave.open(str(path),'rb') as f:
        rate = f.getframerate()
        assert rate == 16000 and f.getnchannels() == 1 and f.getsampwidth() == 2
        start = min(f.getnframes(), max(0, round(a*rate)))
        end = min(f.getnframes(), max(start, round(b*rate)))
        f.setpos(start)
        return np.frombuffer(f.readframes(end-start),dtype='<i2').astype(np.float32)/32768.0


@dataclass(frozen=True)
class Word:
    start: float
    end: float
    text: str
    prob: float


@dataclass(frozen=True)
class Cue:
    start: float
    end: float
    text: str
    prob: float


def norm(s):
    return re.sub(r'[^\w\u4e00-\u9fff]+','',s.lower())


def junk(s):
    t=s.strip().lower()
    return not norm(t) or any(p in t for p in BAD_PHRASES)


def decode(audio, recovery=False, refine=False):
    # No prompt leakage, no forced silence deletion, no previous-window text loop.
    result = MODEL.transcribe(audio, language=LANGUAGE, task='transcribe',
        beam_size=5, temperature=(0.0,0.2) if recovery else 0.0,
        no_speech_threshold=0.90 if recovery else 0.80,
        logprob_threshold=-1.5, compression_ratio_threshold=2.4,
        condition_on_previous_text=False, word_timestamps=True, regroup=False,
        vad=False, suppress_silence=False, suppress_word_ts=False,
        nonspeech_skip=None, max_instant_words=1.0, verbose=None)
    if REFINE_TIMESTAMPS and refine and any(s.words for s in result.segments):
        try:
            result = MODEL.refine(audio,result,precision=0.15,verbose=None) or result
        except Exception as e:
            print(f'Timestamp refinement unavailable: {e}',flush=True)
    return result


def extract(result, offset, a, b, total, recovery=False):
    words=[]
    for s in result.segments:
        if junk(s.text):
            continue
        sw=s.words or []
        # Segment-only timestamps are retained with lower confidence.
        if not sw:
            # Keep recognised text with segment timestamps rather than silently losing it.
            x,y=offset+float(s.start),offset+float(s.end)
            if math.isfinite(x) and math.isfinite(y) and a <= (x+y)/2 < b and y>x:
                words.append(Word(max(0,x),min(total,y),s.text,0.30))
            continue
        probs=[float(w.probability) for w in sw if w.probability is not None]
        avg=sum(probs)/len(probs) if probs else 0.5
        ns=getattr(s,'no_speech_prob',None)
        if avg < (0.30 if recovery else 0.20):
            continue
        if ns is not None and ns>0.90 and avg<0.50:
            continue
        for w in sw:
            x,y=offset+float(w.start),offset+float(w.end)
            if not (math.isfinite(x) and math.isfinite(y)):
                continue
            mid=(x+y)/2
            if not (a<=mid<b or (b==total and mid==b)):
                continue
            x,y=max(0,x),min(total,y)
            if y<x or not w.word.strip():
                continue
            words.append(Word(x,y,w.word,float(w.probability) if w.probability is not None else avg))
    return sorted(words,key=lambda w:(w.start,w.end))


def group(words):
    out=[]; pending=[]
    def flush():
        if not pending:return
        text=''.join(w.text for w in pending).strip()
        if not junk(text):
            out.append(Cue(pending[0].start,max(w.end for w in pending),text,
                           sum(w.prob for w in pending)/len(pending)))
        pending.clear()
    for w in words:
        if pending:
            text=''.join(x.text for x in pending).strip()
            if (w.start-pending[-1].end>GAP_SPLIT or len(text+w.text.strip())>MAX_CHARS
                or text.endswith(('。','？','！','；','?','!',';'))):
                flush()
        pending.append(w)
    flush()
    return out


def overlap(a,b):
    return max(0.0,min(a.end,b.end)-max(a.start,b.start))


def stretched(c):
    return c.end-c.start>max(3.0,len(norm(c.text))*.65+1.0)


def merge(primary, secondary):
    # First repair stretched timings, then recover additional uncovered utterances.
    # Alternate text is never inserted on top of an existing utterance.
    out=list(primary)
    for i,p in enumerate(out):
        if not (stretched(p) or p.prob<.32):continue
        matches=[c for c in secondary if norm(c.text)==norm(p.text)
                 and overlap(c,p)>0 and (p.end-p.start>1.5*(c.end-c.start) or p.prob<.32)
                 and c.prob>=max(.42,p.prob-.12)]
        if matches:
            out[i]=max(matches,key=lambda c:(c.prob,-(c.end-c.start)))
    added=0
    for c in secondary:
        if any(norm(c.text)==norm(p.text) and overlap(c,p)>0 for p in out):
            continue
        if any(overlap(c,p)>0.10 for p in out):
            continue
        if c.prob>=0.36:
            out.append(c);added+=1
    return sorted(out,key=lambda c:(c.start,c.end)),added


def pass_words(path,total,progress,lo,hi,label,recovery=False):
    all_words=[]
    for idx in range(math.ceil(total/WINDOW)):
        a=idx*WINDOW;b=min(total,a+WINDOW)
        x=max(0,a-CONTEXT);y=min(total,b+CONTEXT)
        audio=read_audio(path,x,y)
        if audio.size:
            result=decode(audio,recovery=recovery)
            all_words.extend(extract(result,x,a,b,total,recovery))
        progress.update(done=lo+(hi-lo)*b/total,total=1.0,stage=label,position=b,duration=total)
    return group(all_words)


def gaps(cues,total):
    out=[]; end=0.0
    for c in sorted(cues,key=lambda c:c.start):
        if c.start-end>=GAP_FILL_MIN:out.append((end,c.start))
        end=max(end,c.end)
    if total-end>=GAP_FILL_MIN:out.append((end,total))
    return out


def audible(path,a,b):
    # Only skip near-silence. Music is deliberately NOT classified as silence.
    import numpy as np
    audio=read_audio(path,a,b)
    if not audio.size:return False
    for i in range(0,len(audio),1600):
        block=audio[i:i+1600]
        if float(np.sqrt(np.mean(block*block))) >= 10**(MIN_ACTIVE_DB/20):
            return True
    return False


def recovery_windows(cues,raw,total):
    regions=[(a,b) for a,b in gaps(cues,total) if audible(raw,a,b)]
    regions.extend((c.start,c.end) for c in cues if stretched(c) or c.prob<.32)
    merged=[]
    for a,b in sorted(regions):
        a=max(0,a-RECOVERY_PAD);b=min(total,b+RECOVERY_PAD)
        if merged and a<=merged[-1][1]+.5:
            merged[-1]=(merged[-1][0],max(b,merged[-1][1]))
        else:merged.append((a,b))
    jobs=[]
    for a,b in merged:
        while a<b-.01:
            z=min(b,a+MAX_RECOVERY_WINDOW)
            jobs.append((a,z));a=z
    return jobs


def local_candidates(audio,offset,a,b,total,needs_refine):
    result=decode(audio,recovery=True,refine=False)
    words=extract(result,offset,a,b,total,True)
    if REFINE_TIMESTAMPS and needs_refine and any(s.words for s in result.segments):
        try:
            result=MODEL.refine(audio,result,precision=.15,verbose=None) or result
            refined=extract(result,offset,a,b,total,True)
            if refined:words=refined
        except Exception as e:print(f'Refine skipped: {e}',flush=True)
    return group(words)


def selective_recovery(cues,raw,source,root,total,progress):
    jobs=recovery_windows(cues,raw,total)
    if not jobs:return cues,0,0.0
    # A single stereo conversion preserves channel information for Demucs.
    clips=[]; padded=[]; stem_dir=root/'stems'
    progress.update(done=.74,stage=f'Preparing {len(jobs)} suspect clips')
    for i,(a,b) in enumerate(jobs):
        x=max(0,a-.7);y=min(total,b+.7)
        padded.append((x,y))
        clips.append(root/f'clip_{i:05d}.wav')
    if USE_DEMUCS:
        try:
            stereo=root/'stereo.wav';convert(source,stereo,44100,2)
            for clip,(x,y) in zip(clips,padded):cut_stereo(stereo,clip,x,y)
            progress.update(done=.76,stage=f'Demucs: {len(clips)} selected clips')
            separate_batch(clips,stem_dir)
        except Exception as e:print(f'Demucs fallback: {e}',flush=True)
    added=0;vocal_seconds=0.0
    for i,((a,b),(x,y),clip) in enumerate(zip(jobs,padded,clips)):
        needs_refine=any(stretched(c) and c.start<b and c.end>a for c in cues)
        stem=stem_dir/'htdemucs'/clip.stem/'vocals.wav'
        path=raw; offset=x
        if USE_DEMUCS and stem.is_file():
            try:
                vocal=root/f'vocal_{i:05d}.wav';convert(stem,vocal,16000,1)
                if abs(duration(vocal)-(y-x))>.10:raise RuntimeError('Vocal timeline mismatch')
                path=vocal;vocal_seconds+=y-x
            except Exception as e:print(f'Vocal fallback: {e}',flush=True)
        audio=read_audio(raw,x,y) if path==raw else read_audio(path,0,duration(path))
        if audio.size:
            try:
                alt=local_candidates(audio,offset,a,b,total,needs_refine)
                cues,n=merge(cues,alt);added+=n
            except Exception as e:print(f'Recovery clip {i+1} failed: {e}',flush=True)
        progress.update(done=.80+.19*(i+1)/len(jobs),stage=f'Smart recovery {i+1}/{len(jobs)}',position=b,duration=total)
    return cues,added,vocal_seconds


def stamp(ms):
    h,r=divmod(ms,3600000);m,r=divmod(r,60000);s,ms=divmod(r,1000)
    return f'{h:02d}:{m:02d}:{s:02d},{ms:03d}'


def write_srt(cues,path,total):
    # Preserve short/repeated speech. Only resolve actual timing overlaps.
    clean=[]; limit=round(total*1000)
    for c in sorted(cues,key=lambda c:(c.start,c.end)):
        a=max(0,min(limit,round((c.start+SUB_OFFSET)*1000)))
        b=max(0,min(limit,round((c.end+SUB_OFFSET)*1000)))
        if clean and a<clean[-1][1]:
            pa,pb,pt=clean[-1]
            if a>pa:clean[-1]=(pa,a,pt)
            else:a=pb
        if b<=a:
            if b<a:continue
            b=min(limit,a+60)
        if a<b:clean.append((a,b,c.text))
    with open(path,'w',encoding='utf-8') as f:
        for i,(a,b,t) in enumerate(clean,1):
            f.write(f'{i}\n{stamp(a)} --> {stamp(b)}\n{t}\n\n')
    return len(clean)


def transcribe_to_srt(source,srt_file,progress):
    with tempfile.TemporaryDirectory(prefix='srt_v3_') as tmp:
        root=Path(tmp);raw=root/'original.wav'
        progress.update(done=0,total=1,stage='Preparing audio')
        convert(source,raw,16000,1);total=duration(raw)
        if total<=0:raise RuntimeError('Empty audio')
        cues=pass_words(raw,total,progress,.03,.73,'Whisper: original audio')
        cues,added,seconds=selective_recovery(cues,raw,source,root,total,progress)
        count=write_srt(cues,srt_file,total)
        if not count:raise RuntimeError('No dialogue recognised')
        suspicious=sum(stretched(c) for c in cues)
        progress.update(done=1,total=1,stage='Completed',position=total,duration=total)
        return (f'Smart V3 | {count} subtitles | +{added} recovered\n'
                f'Demucs processed: {seconds:.1f}s / {total:.1f}s\n'
                f'Long timings to review: {suspicious}')


def fmt_time(sec):
    return time.strftime('%H:%M:%S',time.gmtime(max(0,int(sec))))


async def run_bot():
    from pyrogram import Client, filters
    api_id=int(os.environ.get('API_ID') or API_ID)
    api_hash=os.environ.get('API_HASH') or API_HASH
    token=os.environ.get('BOT_TOKEN') or BOT_TOKEN
    app=Client('accurate_srt_bot_v3',api_id=api_id,api_hash=api_hash,bot_token=token)
    lock=asyncio.Lock()
    async def edit(msg,text):
        try:await msg.edit_text(text)
        except Exception:pass
    @app.on_message(filters.command('start') & filters.private)
    async def start(c,m):
        await m.reply_text('🎬 SRT Bot V3 – Smart Mode\nWhisper Large V3 + Selective Demucs\nVideo / Audio / Voice ပို့ပါ။ တရုတ်စကားပြော SRT ထုတ်ပေးပါမယ်။')
    @app.on_message((filters.video|filters.audio|filters.document|filters.voice)&filters.private)
    async def media(c,m):
        item=m.video or m.audio or m.document or m.voice
        filename=getattr(item,'file_name',None) or f'voice_{m.id}'
        if filename.lower().endswith('.srt'):return
        status=await m.reply_text('📥 ဖိုင်လက်ခံရရှိပါပြီ။')
        with tempfile.TemporaryDirectory(prefix='telegram_srt_') as tmp:
            try:
                target=Path(tmp)/(re.sub(r'[\\/:*?"<>|]','_',Path(filename).stem)+'.srt')
                src=await m.download(file_name=tmp+'/')
                if not src:raise RuntimeError('Download failed')
                await edit(status,'⏳ AI processing queue...')
                async with lock:
                    progress={'done':0,'stage':'Starting'};start_time=time.monotonic()
                    job=asyncio.create_task(asyncio.to_thread(transcribe_to_srt,src,target,progress))
                    while not job.done():
                        try:await asyncio.wait_for(asyncio.shield(job),UPDATE_EVERY)
                        except asyncio.TimeoutError:
                            p=max(0,min(1,progress.get('done',0)))
                            bar='▓'*int(p*12)+'░'*(12-int(p*12))
                            elapsed=time.monotonic()-start_time
                            eta=fmt_time(elapsed*(1-p)/p) if .10<p<1 and not str(progress.get('stage','')).startswith('Demucs:') else 'တွက်ချက်နေဆဲ'
                            await edit(status,f'⚙️ {progress.get("stage")}\n{bar} {p:.0%}\n🕒 ကြာချိန်: {fmt_time(elapsed)}\n⏳ ခန့်မှန်းကျန်ချိန်: {eta}\n🎧 {fmt_time(progress.get("position",0))} / {fmt_time(progress.get("duration",0))}')
                    info=await job
                await m.reply_document(str(target),caption=f'✅ SRT ပြီးပါပြီ။\n{info}')
                await edit(status,'✅ ပြီးပါပြီ။')
            except Exception as e:
                await edit(status,f'❌ {e}')
    async with app:
        print('SRT Bot V3 Smart online',flush=True)
        await asyncio.Event().wait()


def main():
    p=argparse.ArgumentParser();p.add_argument('--file');p.add_argument('--output');p.add_argument('--no-demucs',action='store_true');p.add_argument('--no-refine',action='store_true');args, _ = p.parse_known_args()
    global USE_DEMUCS,REFINE_TIMESTAMPS
    if args.no_demucs:USE_DEMUCS=False
    if args.no_refine:REFINE_TIMESTAMPS=False
    install_dependencies(bot=not args.file);load_model()
    if args.file:
        output=args.output or str(Path(args.file).with_suffix('.srt'))
        print(transcribe_to_srt(args.file,output,{}));print(output)
    else:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            asyncio.run(run_bot())
        else:
            import nest_asyncio
            nest_asyncio.apply(loop)
            loop.run_until_complete(run_bot())


if __name__=='__main__':main()
