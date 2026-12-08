import os, asyncio, subprocess, sys, time, re, shutil

# 1. Dependency များ ထည့်သွင်းခြင်း
def install_dependencies():
    packages = ["stable-ts", "pyrogram", "tgcrypto", "nest_asyncio", "demucs"]
    for package in packages:
        try:
            p_name = "stable_whisper" if package == "stable-ts" else package.replace("-", "_")
            __import__(p_name)
        except ImportError:
            print(f"📦 Installing {package}...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-U", package])

install_dependencies()

import nest_asyncio
import stable_whisper
from pyrogram import Client, filters
from pyrogram.types import Message

nest_asyncio.apply()


# 2. Bot Config
API_ID = 39266853
API_HASH = "5ce25081895cf0d95f08382e8a8a1ebc"
BOT_TOKEN = "8462550170:AAEiJ998ntQNvUBTqfin82msFOrnveADyj8"

UPDATE_EVERY = 5  # Progress message ကို စက္ကန့်ဘယ်လောက်တစ်ခါ update လုပ်မလဲ

# ---------- စာတန်းထိုး အချိန်/အရှည် ချိန်ညှိရန် ----------
MAX_CHARS = 16        # စာတန်းတစ်ကြောင်းမှာ အများဆုံး စာလုံးရေ (တရုတ်စာ) - ရှည်နေရင် လျှော့ပါ
GAP_SPLIT = 0.6       # စကားရပ်ထားတဲ့ ကြားအချိန် (စက္ကန့်) ဒီထက်ကျော်ရင် စာတန်းခွဲမယ်
MIN_DUR = 0.30        # ဒီထက်တိုတဲ့ စာတန်းကို ဖယ်မယ် (hallucination ဖြစ်တတ်)
SUB_OFFSET = 0.3      # စာတန်းတစ်ခုလုံး ရှေ့/နောက်ရွှေ့ရန် (စက္ကန့်)။
                      # စာတန်းက စကားမပြောခင် စောပေါ်နေရင် အပေါင်း (+0.3)၊
                      # စာတန်းက နောက်ကျနေရင် အနှုတ် (-0.3)

USE_DEMUCS = True     # ဂီတ/သီချင်းသံ ဖယ်ပြီး စကားသံကိုပဲ ယူမယ် (GPU memory နည်းနည်း ပိုသုံး၊ ပိုနှေးမယ်)

# Whisper က စကားမပါတဲ့ အပိုင်းမှာ ထုတ်တတ်တဲ့ watermark / hallucination စာသားများ
BAD_PHRASES = (
    "created with free version",
    "for non-commercial use",
    "amara.org",
    "subtitles by",
    "subtitle by",
    "thanks for watching",
    "请不吝点赞",
    "字幕由",
    "字幕志愿者",
    "感谢观看",
    "谢谢观看",
    "以下是普通话的对话",
)

app = Client("accurate_srt_bot", api_id=API_ID, api_hash=API_HASH, bot_token=BOT_TOKEN)

# 3. Large-v3 Model ကို စတင်ဖတ်ခြင်း
print("⏳ AI Model (Large-v3) ကို Loading လုပ်နေပါတယ်။ ခေတ္တစောင့်ဆိုင်းပေးပါ...")
model = stable_whisper.load_model('large-v3', device='cuda')
print("✅ AI Model Ready ဖြစ်သွားပါပြီ။")


# ---------- Helper များ ----------

def get_srt_name(m: Message) -> str:
    """ပို့လိုက်တဲ့ ဖိုင်အမည်အတိုင်း SRT အမည်ပေးခြင်း"""
    media = m.video or m.audio or m.document or m.voice
    name = getattr(media, "file_name", None)
    if not name:
        name = f"voice_{m.id}"
    base = os.path.splitext(name)[0]
    base = re.sub(r'[\\/:*?"<>|]', "_", base).strip() or f"file_{m.id}"
    return base + ".srt"


def fmt_time(sec: float) -> str:
    """စက္ကန့်ကို 00:00 / 0:00:00 ပုံစံပြောင်းခြင်း"""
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
        pass  # MessageNotModified / FloodWait စတာတွေကို လျစ်လျူရှု


def is_junk(text: str) -> bool:
    t = text.strip().lower()
    return any(p in t for p in BAD_PHRASES)


def to_wav(file_path: str) -> str:
    """အသံကို 16kHz mono WAV အဖြစ် အရင်ပြောင်းမယ်။
    ဗီဒီယိုထဲက audio start offset / VFR ကြောင့် အချိန်လွဲတာကို လျှော့ပေးတယ်။"""
    wav_path = os.path.splitext(file_path)[0] + "_16k.wav"
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-i", file_path, "-vn", "-ac", "1", "-ar", "16000",
             "-af", "aresample=async=1:first_pts=0", wav_path],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        return wav_path
    except Exception:
        return file_path


_TS = re.compile(r"(\d+):(\d+):(\d+),(\d+)")


def shift_srt(srt_file: str, offset: float):
    """SRT ဖိုင်ထဲက အချိန်အားလုံးကို offset စက္ကန့် ရွှေ့မယ်"""
    if not offset:
        return

    def conv(mo):
        h, m, s, ms = map(int, mo.groups())
        total = max(0.0, h * 3600 + m * 60 + s + ms / 1000 + offset)
        total_ms = int(round(total * 1000))
        h, rem = divmod(total_ms, 3600000)
        m, rem = divmod(rem, 60000)
        s, ms = divmod(rem, 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

    with open(srt_file, "r", encoding="utf-8") as f:
        data = f.read()
    with open(srt_file, "w", encoding="utf-8") as f:
        f.write(_TS.sub(conv, data))


# ---------- Transcription ----------

def _run_transcribe(audio_path: str, on_progress, use_denoiser: bool):
    kwargs = dict(
        language='zh',
        task='transcribe',
        beam_size=5,
        temperature=0,
        # သီချင်း/ဂီတပါတဲ့ အပိုင်းတွေ မကျန်စေဖို့ ဖယ်ထုတ်တာ လျှော့ထားတယ်
        no_speech_threshold=0.8,
        logprob_threshold=-1.5,
        compression_ratio_threshold=2.4,
        initial_prompt="以下是普通话的对话和歌曲。",
        condition_on_previous_text=False,
        # --- အချိန်တိကျစေရန် ---
        word_timestamps=True,        # စကားလုံးတစ်လုံးချင်း အချိန်ယူမယ်
        vad=True,                    # Silero VAD နဲ့ စကားပြောတဲ့ အပိုင်းကိုပဲ ယူမယ်
        vad_threshold=0.3,           # နိမ့်လေ ဂီတနောက်ခံထဲက စကားကို ပိုဖမ်းနိုင်လေ
        suppress_silence=True,       # တိတ်ဆိတ်တဲ့အပိုင်းမှာ စာတန်း မဆန့်စေရန်
        suppress_word_ts=True,
        nonspeech_error=0.1,
        only_voice_freq=False,       # ဂီတ/သီချင်းပါရင် True က အချိန်လွဲစေတတ်
        min_word_dur=0.2,
        regroup=False,               # အောက်မှာ ကိုယ်တိုင် ပြန်ခွဲမယ်
        progress_callback=on_progress,
    )
    if use_denoiser:
        kwargs["denoiser"] = "demucs"
        kwargs["denoiser_options"] = dict(device="cuda")
    return model.transcribe(audio_path, **kwargs)


def transcribe_to_srt(file_path: str, srt_file: str, progress: dict):
    def on_progress(seek, total):
        progress["done"] = float(seek)
        progress["total"] = float(total)

    audio_path = to_wav(file_path)

    try:
        result = _run_transcribe(audio_path, on_progress, USE_DEMUCS)
    except Exception as e:
        if USE_DEMUCS:
            print(f"⚠️ Demucs အလုပ်မလုပ်လို့ မသုံးဘဲ ပြန်လုပ်ပါမယ်: {e}")
            result = _run_transcribe(audio_path, on_progress, False)
        else:
            raise

    # watermark / hallucination ဖယ်ထုတ်ခြင်း
    result.segments[:] = [s for s in result.segments if not is_junk(s.text)]

    # --- ပြန်ခွဲခြင်း: စာကြောင်းတိုတိုနဲ့ စကားနဲ့ကိုက်အောင် ---
    result.split_by_punctuation(['。', '？', '！', '；', '?', '!', ';'])
    result.split_by_gap(GAP_SPLIT)
    result.split_by_length(max_chars=MAX_CHARS)

    # မလိုအပ်တာတွေ ဖယ်ခြင်း: တိုလွန်းတာ၊ အချည်းနှီးစာသား၊ ထပ်နေတာ
    cleaned, prev_text = [], None
    for s in result.segments:
        text = s.text.strip()
        if not text or is_junk(text):
            continue
        if (s.end - s.start) < MIN_DUR:
            continue
        if not re.search(r"[\w\u4e00-\u9fff]", text):  # သင်္ကေတချည်းပဲဆိုရင်
            continue
        if text == prev_text:  # ထပ်တူ ထပ်နေတာ (loop hallucination)
            continue
        cleaned.append(s)
        prev_text = text
    result.segments[:] = cleaned

    result.to_srt_vtt(srt_file, word_level=False)
    shift_srt(srt_file, SUB_OFFSET)


async def show_transcribe_progress(status: Message, progress: dict, start: float, stop: asyncio.Event):
    """Transcribe လုပ်နေစဉ် ရာခိုင်နှုန်း၊ ကြာချိန်၊ ပြီးမယ့်အချိန် ပြခြင်း"""
    last_text = ""
    while not stop.is_set():
        try:
            await asyncio.wait_for(stop.wait(), timeout=UPDATE_EVERY)
            break
        except asyncio.TimeoutError:
            pass

        elapsed = time.time() - start
        total = progress.get("total", 0)
        done = progress.get("done", 0)
        p = done / total if total else 0

        if p >= 0.03:
            eta = elapsed / p * (1 - p)
            eta_text = f"⏳ ပြီးဖို့ ကျန်ချိန်: ~{fmt_time(eta)}"
        else:
            eta_text = "⏳ ပြီးဖို့ ကျန်ချိန်: တွက်ချက်နေဆဲ..."

        text = (
            "⚙️ AI စနစ်က အသံတွေကို စာသားအဖြစ် ပြောင်းလဲနေပါတယ်...\n\n"
            f"{progress_bar(p)} {p * 100:.0f}%\n"
            f"🎧 {fmt_time(done)} / {fmt_time(total)}\n"
            f"🕒 ကြာချိန်: {fmt_time(elapsed)}\n"
            f"{eta_text}"
        )
        if text != last_text:
            await safe_edit(status, text)
            last_text = text


# 4. /start Command နှင့် နှုတ်ဆက်စာ
@app.on_message(filters.command("start") & filters.private)
async def start_command(c: Client, m: Message):
    welcome_text = (
        "👋 မင်္ဂလာပါဗျာ။ ကျွန်တော်ကတော့ Video/Audio တွေကို စာတန်းထိုး (SRT) ဖိုင်အဖြစ် "
        "အလိုအလျောက် ပြောင်းလဲပေးမယ့် AI Bot ဖြစ်ပါတယ်။\n\n"
        "🎬 စာတန်းထိုးချင်တဲ့ ဗီဒီယို (Video)၊ အသံဖိုင် (Audio) သို့မဟုတ် Voice Message တွေကို "
        "ကျွန်တော့်ဆီ ပို့ပေးလိုက်ရုံပါပဲဗျာ။"
    )
    await m.reply_text(welcome_text)


# 5. မီဒီယာဖိုင်များ လက်ခံဆောင်ရွက်ပေးသည့်အပိုင်း
@app.on_message((filters.video | filters.audio | filters.document | filters.voice) & filters.private)
async def handle_media(c: Client, m: Message):
    if m.document and m.document.file_name and m.document.file_name.lower().endswith(".srt"):
        return

    status = await m.reply_text("📥 ဖိုင်ကို လက်ခံရရှိပါပြီ။ ဒေါင်းလုဒ်ဆွဲနေပါတယ်...")
    job_start = time.time()

    work_dir = os.path.abspath(f"job_{m.chat.id}_{m.id}")
    os.makedirs(work_dir, exist_ok=True)
    srt_file = os.path.join(work_dir, get_srt_name(m))

    # Download progress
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

        await safe_edit(status, "⚙️ AI စနစ်က အသံတွေကို စာသားအဖြစ် ပြောင်းလဲနေပါပြီ...\n⏳ ပြီးဖို့ ကျန်ချိန်: တွက်ချက်နေဆဲ...")

        progress = {"done": 0.0, "total": 0.0}
        tr_start = time.time()
        updater = asyncio.create_task(show_transcribe_progress(status, progress, tr_start, stop))

        await asyncio.to_thread(transcribe_to_srt, file_path, srt_file, progress)

        stop.set()
        await updater

        if os.path.exists(srt_file):
            total_time = fmt_time(time.time() - job_start)
            await m.reply_document(
                srt_file,
                caption=f"✅ SRT ဖိုင်ကို အောင်မြင်စွာ ထုတ်လုပ်ပေးပြီးပါပြီ။\n🕒 စုစုပေါင်း ကြာချိန်: {total_time}"
            )
        else:
            await m.reply_text("❌ SRT ဖိုင် ထုတ်လို့မရပါ။")

    except Exception as e:
        await m.reply_text(f"❌ ချို့ယွင်းချက်ရှိနေပါသည်- {str(e)}")
    finally:
        stop.set()
        if updater and not updater.done():
            updater.cancel()
        shutil.rmtree(work_dir, ignore_errors=True)
        try:
            await status.delete()
        except Exception:
            pass


# 6. Main Loop (Colab ပေါ်မှာ ဆက်တိုက် Run နေစေရန်)
async def run_bot():
    async with app:
        print("\n🚀🚀🚀 SRT BOT သည် အွန်လိုင်းပေါ်သို့ ရောက်ရှိသွားပါပြီ (Online ဖြစ်နေပါပြီ) 🚀🚀🚀")
        while True:
            await asyncio.sleep(1)


if __name__ == "__main__":
    loop = asyncio.get_event_loop()
    loop.run_until_complete(run_bot())
