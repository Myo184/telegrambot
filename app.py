import os, asyncio, subprocess, sys, time, re, shutil


# ============ 1. Dependency (မရှိမှ install လုပ်မယ်၊ -U မသုံးတော့) ============
def ensure(module: str, pkg: str = None):
    try:
        __import__(module)
    except ImportError:
        pkg = pkg or module
        print(f"📦 Installing {pkg}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])


for _m, _p in [("pyrogram", "pyrogram"), ("tgcrypto", "tgcrypto"),
               ("nest_asyncio", "nest_asyncio"), ("funasr", "funasr"),
               ("modelscope", "modelscope"), ("demucs", "demucs")]:
    ensure(_m, _p)

import nest_asyncio
from pyrogram import Client, filters
from pyrogram.types import Message

nest_asyncio.apply()


# ============ 2. Config ============
API_ID = 39266853
API_HASH = "5ce25081895cf0d95f08382e8a8a1ebc"
BOT_TOKEN = "8462550170:AAEiJ998ntQNvUBTqfin82msFOrnveADyj8"

DEVICE = "cuda"
UPDATE_EVERY = 5

# Engine: "funasr" (မြန်၊ Mandarin) | "whisperx" (ပိုခိုင်၊ ပထမအကြိမ် install ကြာ) | "both"
DEFAULT_ENGINE = "funasr"

# သီချင်းသံ/BGM ကို ဖယ်ပြီး စကားပြောသံ (vocals) ကိုပဲ ယူမလား
SEPARATE_VOCALS = True

# ---------- စာတန်းထိုး အချိန်/အရှည် ----------
MAX_CHARS = 16
GAP_SPLIT = 0.6
MIN_DUR = 0.30
START_OFFSET = 0.0    # စာတန်းစောနေရင် အပေါင်း (ဥပမာ 0.3)
END_OFFSET = 0.0

BAD_PHRASES = (
    "created with free version", "for non-commercial use", "amara.org",
    "subtitles by", "subtitle by", "thanks for watching",
    "请不吝点赞", "订阅", "字幕由", "字幕志愿者", "感谢观看", "谢谢观看",
    "以下是普通话的对话",
)

PUNCT_END = set("。？！；?!;")
PUNCT_SOFT = set("，、,：:")
WORD_RE = re.compile(r"[\w\u4e00-\u9fff]")

app = Client("accurate_srt_bot", api_id=API_ID, api_hash=API_HASH, bot_token=BOT_TOKEN)

user_engine = {}
user_vocals = {}
gpu_lock = asyncio.Lock()
_models = {}


# ============ Helper များ ============
def get_base_name(m: Message) -> str:
    media = m.video or m.audio or m.document or m.voice
    name = getattr(media, "file_name", None) or f"voice_{m.id}"
    base = os.path.splitext(name)[0]
    return re.sub(r'[\\/:*?"<>|]', "_", base).strip() or f"file_{m.id}"


def fmt_time(sec: float) -> str:
    sec = max(0, int(sec))
    m, s = divmod(sec, 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def progress_bar(p: float, length: int = 12) -> str:
    p = min(max(p, 0.0), 1.0)
    filled = int(p * length)
    return "▓" * filled + "░" * (length - filled)


async def safe_edit(msg: Message, text: str):
    try:
        await msg.edit_text(text)
    except Exception:
        pass


def is_junk(text: str) -> bool:
    t = text.strip().lower()
    return any(p in t for p in BAD_PHRASES)


def run_ffmpeg(args):
    subprocess.run(["ffmpeg", "-y", *args], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def to_wav16(src: str, dst: str) -> str:
    """16kHz mono WAV (အသံပမာဏ ညှိပေး၊ video offset/VFR ကြောင့် လွဲတာ လျှော့)"""
    try:
        run_ffmpeg(["-i", src, "-vn", "-ac", "1", "-ar", "16000",
                    "-af", "aresample=async=1:first_pts=0,highpass=f=80,dynaudnorm",
                    dst])
        return dst
    except Exception:
        return src


def separate_vocals(file_path: str, work_dir: str):
    """Demucs နဲ့ BGM/သီချင်းသံ ဖယ်ပြီး vocals အပိုင်းကိုပဲ ယူမယ်။ မရရင် None"""
    try:
        src = os.path.join(work_dir, "src_44k.wav")
        run_ffmpeg(["-i", file_path, "-vn", "-ac", "2", "-ar", "44100", src])
        out = os.path.join(work_dir, "sep")
        r = subprocess.run(
            [sys.executable, "-m", "demucs.separate", "-n", "htdemucs",
             "--two-stems", "vocals", "-d", DEVICE, "-o", out, src],
            capture_output=True, text=True,
        )
        vocals = os.path.join(out, "htdemucs", "src_44k", "vocals.wav")
        if r.returncode == 0 and os.path.exists(vocals):
            return vocals
        print("⚠️ Demucs မအောင်မြင်ပါ:", r.stderr[-500:])
    except Exception as e:
        print("⚠️ Vocal separation error:", e)
    return None


# ============ စာလုံးအချိန် → စာတန်းကြောင်း ============
# tokens = [(စာလုံး, start, end)]  ("\n" = အပိုင်းဆုံး၊ start=None = ပုဒ်ဖြတ်)
def build_lines(tokens):
    lines, cur = [], []
    last_end = None

    def count(c):
        return sum(1 for t in c if WORD_RE.match(t[0]))

    def flush():
        nonlocal cur
        timed = [t for t in cur if t[1] is not None]
        text = "".join(t[0] for t in cur).strip(" ，。、；,;:：")
        if text and timed:
            lines.append((timed[0][1], timed[-1][2], text))
        cur = []

    for ch, s, e in tokens:
        if ch == "\n":
            flush()
            continue
        if s is not None and last_end is not None and s - last_end > GAP_SPLIT and cur:
            flush()
        cur.append((ch, s, e))
        if s is not None:
            last_end = e
        n = count(cur)
        if ch in PUNCT_END:
            flush()
        elif ch in PUNCT_SOFT and n >= MAX_CHARS * 0.6:
            flush()
        elif n >= MAX_CHARS:
            flush()
    flush()
    return lines


def srt_time(t: float) -> str:
    ms = round(max(0.0, t) * 1000)
    h, r = divmod(ms, 3600000)
    m, r = divmod(r, 60000)
    s, ms = divmod(r, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(lines, srt_file: str):
    out, prev = [], None
    for s, e, t in lines:
        t = t.strip()
        if not t or is_junk(t) or not WORD_RE.search(t):
            continue
        if (e - s) < MIN_DUR or t == prev:
            continue
        out.append([s + START_OFFSET, e + END_OFFSET, t])
        prev = t
    for i in range(len(out) - 1):
        limit = out[i + 1][0] - 0.02
        if out[i][1] > limit:
            out[i][1] = max(out[i][0] + 0.1, limit)
    with open(srt_file, "w", encoding="utf-8") as f:
        for i, (s, e, t) in enumerate(out, 1):
            f.write(f"{i}\n{srt_time(s)} --> {srt_time(e)}\n{t}\n\n")


# ============ Engine 1: FunASR ============
def get_funasr():
    if "fa" not in _models:
        from funasr import AutoModel
        _models["fa"] = AutoModel(
            model="paraformer-zh", vad_model="fsmn-vad", punc_model="ct-punc",
            device=f"{DEVICE}:0" if DEVICE == "cuda" else DEVICE,
            disable_update=True,
        )
    return _models["fa"]


def run_funasr(wav_path: str, srt_file: str):
    model = get_funasr()
    res = model.generate(input=wav_path, batch_size_s=300, sentence_timestamp=True)
    items = res[0].get("sentence_info")
    if not items:
        items = [{"text": res[0].get("text", ""), "timestamp": res[0].get("timestamp", [])}]

    tokens = []
    for it in items:
        text = it.get("text", "").strip()
        ts = it.get("timestamp") or []
        wordlike = [i for i, ch in enumerate(text) if WORD_RE.match(ch)]
        if wordlike and len(wordlike) == len(ts):
            m = dict(zip(wordlike, ts))
            for i, ch in enumerate(text):
                if i in m:
                    tokens.append((ch, m[i][0] / 1000, m[i][1] / 1000))
                else:
                    tokens.append((ch, None, None))
        elif "start" in it and "end" in it and wordlike:
            s0, e0 = it["start"] / 1000, it["end"] / 1000
            n, k = len(wordlike), 0
            for ch in text:
                if WORD_RE.match(ch):
                    tokens.append((ch, s0 + (e0 - s0) * k / n, s0 + (e0 - s0) * (k + 1) / n))
                    k += 1
                else:
                    tokens.append((ch, None, None))
        else:
            continue
        tokens.append(("\n", None, None))
    write_srt(build_lines(tokens), srt_file)


# ============ Engine 2: WhisperX (လိုမှ install လုပ်မယ်) ============
def get_whisperx():
    if "wx" not in _models:
        ensure("whisperx", "whisperx")
        import whisperx
        asr = whisperx.load_model(
            "large-v3", DEVICE, compute_type="float16", language="zh",
            asr_options={"initial_prompt": "以下是普通话的对话。",
                         "condition_on_previous_text": False},
        )
        align_model, meta = whisperx.load_align_model(language_code="zh", device=DEVICE)
        _models["wx"] = (whisperx, asr, align_model, meta)
    return _models["wx"]


def run_whisperx(wav_path: str, srt_file: str):
    whisperx, asr, align_model, meta = get_whisperx()
    audio = whisperx.load_audio(wav_path)
    result = asr.transcribe(audio, batch_size=16, language="zh")
    segs = [s for s in result["segments"] if not is_junk(s["text"])]
    aligned = whisperx.align(segs, align_model, meta, audio, DEVICE,
                             return_char_alignments=False)
    tokens = []
    for seg in aligned["segments"]:
        for w in seg.get("words", []):
            if "start" in w and "end" in w:
                tokens.append((w["word"], w["start"], w["end"]))
            else:
                tokens.append((w["word"], None, None))
        tokens.append(("\n", None, None))
    write_srt(build_lines(tokens), srt_file)


ENGINES = {"funasr": run_funasr, "whisperx": run_whisperx}


def transcribe_job(file_path: str, work_dir: str, outputs: dict, use_vocals: bool, stage: dict):
    source = file_path
    if use_vocals:
        stage["label"] = "🎵 BGM/သီချင်းသံ ဖယ်နေပါတယ်"
        vocals = separate_vocals(file_path, work_dir)
        if vocals:
            source = vocals
    wav = to_wav16(source, os.path.join(work_dir, "audio_16k.wav"))
    for name, srt in outputs.items():
        stage["label"] = f"⚙️ {name} နဲ့ စာသားပြောင်းနေပါတယ်"
        ENGINES[name](wav, srt)


async def show_progress(status: Message, start: float, stop: asyncio.Event, stage: dict):
    while not stop.is_set():
        try:
            await asyncio.wait_for(stop.wait(), timeout=UPDATE_EVERY)
            break
        except asyncio.TimeoutError:
            pass
        await safe_edit(
            status,
            f"{stage.get('label', '⚙️ လုပ်ဆောင်နေပါတယ်')}...\n"
            f"🕒 ကြာချိန်: {fmt_time(time.time() - start)}"
        )


# ============ 3. Commands ============
@app.on_message(filters.command("start") & filters.private)
async def start_command(c: Client, m: Message):
    await m.reply_text(
        "👋 မင်္ဂလာပါ။ Video/Audio/Voice ပို့လိုက်ရင် SRT စာတန်းထိုးဖိုင် ထုတ်ပေးပါမယ်။\n\n"
        "⚙️ /engine funasr | whisperx | both\n"
        "🎵 /vocals on | off  (BGM/သီချင်းသံ ဖယ်ခြင်း)"
    )


@app.on_message(filters.command("engine") & filters.private)
async def engine_command(c: Client, m: Message):
    arg = m.command[1].lower() if len(m.command) > 1 else ""
    if arg in ("funasr", "whisperx", "both"):
        user_engine[m.chat.id] = arg
        extra = "\n(whisperx ကို ပထမအကြိမ်သုံးရင် install/download ကြာပါမယ်)" if arg != "funasr" else ""
        await m.reply_text(f"✅ Engine = {arg}{extra}")
    else:
        await m.reply_text(f"လက်ရှိ engine: {user_engine.get(m.chat.id, DEFAULT_ENGINE)}\n"
                           "/engine funasr | whisperx | both")


@app.on_message(filters.command("vocals") & filters.private)
async def vocals_command(c: Client, m: Message):
    arg = m.command[1].lower() if len(m.command) > 1 else ""
    if arg in ("on", "off"):
        user_vocals[m.chat.id] = arg == "on"
        await m.reply_text(f"✅ BGM ဖယ်ခြင်း = {arg}")
    else:
        cur = user_vocals.get(m.chat.id, SEPARATE_VOCALS)
        await m.reply_text(f"BGM ဖယ်ခြင်း: {'on' if cur else 'off'}\n/vocals on | off")


# ============ 4. မီဒီယာဖိုင် လက်ခံခြင်း ============
@app.on_message((filters.video | filters.audio | filters.document | filters.voice) & filters.private)
async def handle_media(c: Client, m: Message):
    if m.document and m.document.file_name and m.document.file_name.lower().endswith(".srt"):
        return

    engine = user_engine.get(m.chat.id, DEFAULT_ENGINE)
    names = ["funasr", "whisperx"] if engine == "both" else [engine]
    use_vocals = user_vocals.get(m.chat.id, SEPARATE_VOCALS)

    status = await m.reply_text("📥 ဖိုင်ကို လက်ခံရရှိပါပြီ။ ဒေါင်းလုဒ်ဆွဲနေပါတယ်...")
    job_start = time.time()

    work_dir = os.path.abspath(f"job_{m.chat.id}_{m.id}")
    os.makedirs(work_dir, exist_ok=True)
    base = get_base_name(m)
    outputs = {
        n: os.path.join(work_dir, f"{base}.srt" if len(names) == 1 else f"{base}.{n}.srt")
        for n in names
    }

    dl_state = {"last": 0.0}

    async def dl_progress(current, total):
        now = time.time()
        if now - dl_state["last"] < UPDATE_EVERY and current < total:
            return
        dl_state["last"] = now
        p = current / total if total else 0
        await safe_edit(
            status,
            "📥 ဖိုင်ကို ဒေါင်းလုဒ်ဆွဲနေပါတယ်...\n\n"
            f"{progress_bar(p)} {p * 100:.0f}%\n"
            f"📦 {current / 1048576:.1f} MB / {total / 1048576:.1f} MB"
        )

    stop = asyncio.Event()
    updater = None

    try:
        file_path = await m.download(file_name=work_dir + "/", progress=dl_progress)

        if gpu_lock.locked():
            await safe_edit(status, "⏳ ရှေ့က ဖိုင်ပြီးဖို့ စောင့်နေပါတယ်...")
        async with gpu_lock:
            stage = {"label": "⚙️ လုပ်ဆောင်နေပါတယ်"}
            updater = asyncio.create_task(show_progress(status, time.time(), stop, stage))
            await asyncio.to_thread(transcribe_job, file_path, work_dir, outputs, use_vocals, stage)
            stop.set()
            await updater

        total_time = fmt_time(time.time() - job_start)
        sent = False
        for n, srt in outputs.items():
            if os.path.exists(srt) and os.path.getsize(srt) > 0:
                await m.reply_document(
                    srt, caption=f"✅ {n} SRT\n🕒 စုစုပေါင်း ကြာချိန်: {total_time}")
                sent = True
        if not sent:
            await m.reply_text("❌ SRT ဖိုင် ထုတ်လို့မရပါ။ (စကားပြောသံ မတွေ့ခြင်း ဖြစ်နိုင်ပါတယ်)")

    except Exception as e:
        await m.reply_text(f"❌ ချို့ယွင်းချက်ရှိနေပါသည်- {e}")
    finally:
        stop.set()
        if updater and not updater.done():
            updater.cancel()
        shutil.rmtree(work_dir, ignore_errors=True)
        try:
            await status.delete()
        except Exception:
            pass


# ============ 5. Main Loop ============
async def run_bot():
    async with app:
        print("\n🚀 SRT BOT Online ဖြစ်နေပါပြီ 🚀")
        # ပထမဖိုင်မြန်စေဖို့ default engine ကို ကြိုတင် load လုပ်ထားမယ်
        if DEFAULT_ENGINE in ("funasr", "both"):
            try:
                async with gpu_lock:
                    print("⏳ FunASR model ကို ကြိုတင် load လုပ်နေပါတယ်...")
                    await asyncio.to_thread(get_funasr)
                    print("✅ FunASR Ready")
            except Exception as e:
                print("⚠️ FunASR preload မအောင်မြင်ပါ:", e)
        while True:
            await asyncio.sleep(1)


if __name__ == "__main__":
    loop = asyncio.get_event_loop()
    loop.run_until_complete(run_bot())
