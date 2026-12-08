"""Chinese dialogue SRT bot: original + vocal stems, overlapping windows, gap recovery.
Run in Colab with GPU. Local mode: python srt_bot_v2.py --file input.mp3
Private configuration is embedded; do not share this file. Environment variables can override it.
"""
import os, sys, re, time, math, asyncio, subprocess, shutil, tempfile, wave, argparse
from dataclasses import dataclass
from pathlib import Path

API_ID = 39266853
API_HASH = '5ce25081895cf0d95f08382e8a8a1ebc'
BOT_TOKEN = '8462550170:AAEiJ998ntQNvUBTqfin82msFOrnveADyj8'

MAX_CHARS = 16
WINDOW = 18.0
CONTEXT = 3.0
GAP_SPLIT = 0.50
GAP_FILL_MIN = 0.80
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
        packages += [('pyrogram','pyrogram'), ('tgcrypto','tgcrypto')]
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


def separate(stereo, directory):
    # Keep stereo until Demucs has separated the vocals. Do not time-stretch.
    subprocess.run([sys.executable,'-m','demucs','-n','htdemucs','--two-stems','vocals',
                    '-d',DEVICE,'--shifts','1','--out',str(directory),str(stereo)],check=True)
    stem = directory / 'htdemucs' / stereo.stem / 'vocals.wav'
    if not stem.is_file():
        raise RuntimeError('Demucs did not return vocals.wav')
    return stem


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


def decode(audio, recovery=False, refine=True):
    # No prompt leakage, no forced silence deletion, no previous-window text loop.
    result = MODEL.transcribe(audio, language=LANGUAGE, task='transcribe',
        beam_size=5, temperature=(0.0,0.2,0.4),
        no_speech_threshold=0.85 if recovery else 0.70,
        logprob_threshold=-1.5, compression_ratio_threshold=2.4,
        condition_on_previous_text=False, word_timestamps=True, regroup=False,
        vad=False, suppress_silence=False, suppress_word_ts=False,
        nonspeech_skip=None, max_instant_words=1.0, verbose=None)
    if REFINE_TIMESTAMPS and refine and any(s.words for s in result.segments):
        try:
            MODEL.refine(audio,result,precision=0.08,single_batch=True,verbose=None)
        except Exception as e:
            print(f'Timestamp refinement unavailable: {e}',flush=True)
    return result


def extract(result, offset, a, b, total, recovery=False):
    words=[]
    for s in result.segments:
        if junk(s.text):
            continue
        sw=s.words or []
        # Segment-only timestamps are not treated as reliable word alignment.
        if not sw:
            print(f'No word alignment at {offset+s.start:.2f}s: {s.text}',flush=True)
            continue
        probs=[float(w.probability) for w in sw if w.probability is not None]
        avg=sum(probs)/len(probs) if probs else 0.5
        ns=getattr(s,'no_speech_prob',None)
        if avg < (0.36 if recovery else 0.25):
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
        if not stretched(p):continue
        matches=[c for c in secondary if norm(c.text)==norm(p.text)
                 and overlap(c,p)>0 and p.end-p.start>1.5*(c.end-c.start)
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


def repair_stretched(cues,paths,total,progress):
    added=0
    suspect=[c for c in cues if stretched(c)]
    for i,c in enumerate(suspect):
        # A bounded local retry can recover timing hidden by an overly long cue.
        a=max(0,c.start-1);b=min(total,c.end+1)
        if b-a>25:continue
        for path in paths:
            audio=read_audio(path,a,b)
            if not audio.size:continue
            alt=group(extract(decode(audio,recovery=True),a,a,b,total,True))
            cues,n=merge(cues,alt);added+=n
        progress.update(stage=f'Checking long timestamps {i+1}/{len(suspect)}')
    return cues,added


def gap_recovery(cues,paths,total,progress):
    intervals=gaps(cues,total)
    # Short local windows, including the leading and trailing gaps.
    jobs=[]
    for a,b in intervals:
        while a<b-0.01:
            z=min(b,a+12.0);jobs.append((a,z));a=z
    added=0
    for i,(a,b) in enumerate(jobs):
        x=max(0,a-1.0);y=min(total,b+1.0)
        for path in paths:
            audio=read_audio(path,x,y)
            if not audio.size:continue
            candidate=group(extract(decode(audio,recovery=True,refine=True),x,a,b,total,True))
            cues,n=merge(cues,candidate);added+=n
        progress.update(done=.88+.11*(i+1)/max(1,len(jobs)),total=1.0,
                        stage='Missing dialogue recovery',position=b,duration=total)
    return cues,added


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
        if b<=a:b=min(limit,a+60)
        if a<b:clean.append((a,b,c.text))
    with open(path,'w',encoding='utf-8') as f:
        for i,(a,b,t) in enumerate(clean,1):
            f.write(f'{i}\n{stamp(a)} --> {stamp(b)}\n{t}\n\n')
    return len(clean)


def transcribe_to_srt(source,srt_file,progress):
    with tempfile.TemporaryDirectory(prefix='srt_audio_') as tmp:
        root=Path(tmp); raw=root/'original.wav'; stereo=root/'stereo.wav'; vocal=root/'vocal.wav'
        progress.update(done=0,total=1,stage='Preparing audio')
        convert(source,raw,16000,1); total=duration(raw)
        if total<=0:raise RuntimeError('Empty audio')
        paths=[raw]; mode='Original only'
        if USE_DEMUCS:
            progress.update(done=.03,stage='Demucs: separating music and voice',duration=total)
            try:
                convert(source,stereo,44100,2)
                stem=separate(stereo,root/'stems');convert(stem,vocal,16000,1)
                if abs(duration(vocal)-total)>.10:raise RuntimeError('Vocal timeline mismatch')
                paths=[vocal,raw];mode='Vocals + original'
            except Exception as e:
                mode='Original only (Demucs failed)';print(f'{mode}: {e}',flush=True)
        if len(paths)==2:
            primary=pass_words(vocal,total,progress,.12,.50,'Vocal dialogue')
            alternative=pass_words(raw,total,progress,.50,.88,'Original audio cross-check',True)
            cues,added=merge(primary,alternative)
        else:
            cues=pass_words(raw,total,progress,.12,.88,'Original audio');added=0
        cues,n=repair_stretched(cues,paths,total,progress);added+=n
        cues,n=gap_recovery(cues,paths,total,progress);added+=n
        count=write_srt(cues,srt_file,total)
        suspicious=sum(stretched(c) for c in cues)
        if not count:raise RuntimeError('No dialogue recognised; no usable SRT')
        progress.update(done=1,total=1,stage='Completed',position=total,duration=total)
        return f'{mode} | {count} subtitles | +{added} recovered | {suspicious} long timings to review'


def fmt_time(sec):
    return time.strftime('%H:%M:%S',time.gmtime(max(0,int(sec))))


async def run_bot():
    from pyrogram import Client, filters
    api_id=int(os.environ.get('API_ID') or API_ID)
    api_hash=os.environ.get('API_HASH') or API_HASH
    token=os.environ.get('BOT_TOKEN') or BOT_TOKEN
    app=Client('accurate_srt_bot_v2',api_id=api_id,api_hash=api_hash,bot_token=token)
    lock=asyncio.Lock()
    async def edit(msg,text):
        try:await msg.edit_text(text)
        except Exception:pass
    @app.on_message(filters.command('start') & filters.private)
    async def start(c,m):
        await m.reply_text('🎬 Video / Audio / Voice ပို့ပါ။ တရုတ်စကားပြော SRT ထုတ်ပေးပါမယ်။')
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
                            await edit(status,f'⚙️ {progress.get("stage")}\n{bar} {p:.0%}\n🕒 {fmt_time(time.monotonic()-start_time)}')
                    info=await job
                await m.reply_document(str(target),caption=f'✅ SRT ပြီးပါပြီ။\n{info}')
                await edit(status,'✅ ပြီးပါပြီ။')
            except Exception as e:
                await edit(status,f'❌ {e}')
    async with app:
        print('SRT Bot V2 online',flush=True)
        await asyncio.Event().wait()


def main():
    p=argparse.ArgumentParser();p.add_argument('--file');p.add_argument('--output');p.add_argument('--no-demucs',action='store_true');p.add_argument('--no-refine',action='store_true');args=p.parse_args()
    global USE_DEMUCS,REFINE_TIMESTAMPS
    if args.no_demucs:USE_DEMUCS=False
    if args.no_refine:REFINE_TIMESTAMPS=False
    install_dependencies(bot=not args.file);load_model()
    if args.file:
        output=args.output or str(Path(args.file).with_suffix('.srt'))
        print(transcribe_to_srt(args.file,output,{}));print(output)
    else:asyncio.run(run_bot())


if __name__=='__main__':main()
