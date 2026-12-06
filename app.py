import os, asyncio, subprocess, sys, time, re, shutil

# 1. Dependency များ ထည့်သွင်းခြင်း
def install_dependencies():
    packages = ["stable-ts", "pyrogram", "tgcrypto", "nest_asyncio"]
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


# 2. Bot Config (Token တွေကို code ထဲမှာ တိုက်ရိုက်မရေးတော့ပါ)
def get_secret(name: str) -> str:
    """Environment variable ကနေ ဖတ်မယ်၊ မရှိရင် Colab Secrets ကနေ ဖတ်မယ်"""
    value = os.environ.get(name)
    if value:
        return value
    try:
        from google.colab import userdata
        value = userdata.get(name)
        if value:
            return value
    except Exception:
        pass
    raise RuntimeError(
        f"{name} မတွေ့ပါ။ Colab ရဲ့ Secrets (🔑) ထဲမှာ {name} ကို ထည့်ပေးပါ "
        f"(သို့မဟုတ် os.environ['{name}'] သတ်မှတ်ပါ)။"
    )


API_ID = int(get_secret("39266853"))
API_HASH = get_secret("5ce25081895cf0d95f08382e8a8a1ebc")
BOT_TOKEN = get_secret("8462550170:AAEiJ998ntQNvUBTqfin82msFOrnveADyj8")

UPDATE_EVERY = 5  # Progress message ကို စက္ကန့်ဘယ်လောက်တစ်ခါ update လုပ်မလဲ

# Whisper က စကားမပါတဲ့ အပိုင်းမှာ ထုတ်တတ်တဲ့ watermark / hallucination စာသားများ
BAD_PHRASES = (
    "created with free version",
    "for non-commercial use",
    "amara.org",
    "subtitles by",
    "subtitle by",
    "thanks for watching",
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


# ---------- Transcription ----------

def transcribe_to_srt(file_path: str, srt_file: str, progress: dict):
    # stable-ts က (ပြီးသွားတဲ့ စက္ကန့်, စုစုပေါင်း စက္ကန့်) ကို ပို့ပေးပါတယ်
    def on_progress(seek, total):
        progress["done"] = float(seek)
        progress["total"] = float(total)

    result = model.transcribe(
        file_path,
        language='zh',  # တရုတ်စာအတွက် (လိုအပ်က ပြောင်းနိုင်ပါတယ်)
        task='transcribe',
        beam_size=10,
        temperature=0,
        # စကားမပါတဲ့ အပိုင်းတွေကို ကျော်ဖို့ (watermark hallucination လျှော့ရန်)
        no_speech_threshold=0.6,
        logprob_threshold=-1.0,
        # တရုတ်စကားပြောဆိုတဲ့ အကြောင်း model ကို သိစေရန်
        initial_prompt="以下是普通话的对话。",
        vad=True,
        vad_threshold=0.5,
        condition_on_previous_text=False,
        progress_callback=on_progress,
    )

    # ကျန်နေသေးတဲ့ watermark segment တွေကို ဖယ်ထုတ်ခြင်း
    result.segments[:] = [s for s in result.segments if not is_junk(s.text)]

    result.regroup()
    result.split_by_length(max_chars=35)
    result.to_srt_vtt(srt_file, word_level=False)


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
