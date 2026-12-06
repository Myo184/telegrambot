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

# 2. Bot Config
API_ID = 39266853           # ကိုယ့် API_ID (ဂဏန်း) ထည့်ပါ
API_HASH = "5ce25081895cf0d95f08382e8a8a1ebc"       # ကိုယ့် API_HASH ထည့်ပါ
BOT_TOKEN = "8462550170:AAEiJ998ntQNvUBTqfin82msFOrnveADyj8"     # ကိုယ့် Bot Token ထည့်ပါ

app = Client("accurate_srt_bot", api_id=API_ID, api_hash=API_HASH, bot_token=BOT_TOKEN)

# 3. Large-v3 Model ကို စတင်ဖတ်ခြင်း
print("⏳ AI Model (Large-v3) ကို Loading လုပ်နေပါတယ်။ ခေတ္တစောင့်ဆိုင်းပေးပါ...")
model = stable_whisper.load_model('large-v3', device='cuda')
print("✅ AI Model Ready ဖြစ်သွားပါပြီ။")


# ပို့လိုက်တဲ့ ဖိုင်အမည်အတိုင်း SRT အမည်ပေးခြင်း
def get_srt_name(m: Message) -> str:
    media = m.video or m.audio or m.document or m.voice
    name = getattr(media, "file_name", None)
    if not name:
        name = f"voice_{m.id}"
    base = os.path.splitext(name)[0]
    # ဖိုင်အမည်ထဲက မသုံးနိုင်တဲ့ စာလုံးတွေကို ဖယ်ခြင်း
    base = re.sub(r'[\\/:*?"<>|]', "_", base).strip() or f"file_{m.id}"
    return base + ".srt"


# Transcription ပိုင်း (အမြင့်ဆုံး Precision စနစ်)
def transcribe_to_srt(file_path: str, srt_file: str):
    result = model.transcribe(
        file_path,
        language='zh',  # တရုတ်စာအတွက် (လိုအပ်က ပြောင်းနိုင်ပါတယ်)
        task='transcribe',
        beam_size=10,
        temperature=0,
        no_speech_threshold=None,
        logprob_threshold=None,
        vad=True,
        condition_on_previous_text=False
    )
    # စာတန်းထိုး ဖြတ်တောက်မှုပုံစံ ပြင်ဆင်ခြင်း
    result.regroup()
    result.split_by_length(max_chars=35)
    # Output SRT ဖိုင်ထုတ်ခြင်း
    result.to_srt_vtt(srt_file, word_level=False)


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
    # .srt ဖိုင်တွေကို ကျော်သွားဖို့
    if m.document and m.document.file_name and m.document.file_name.lower().endswith(".srt"):
        return

    status = await m.reply_text("📥 ဖိုင်ကို လက်ခံရရှိပါပြီ။ Processing လုပ်နေပါတယ်...")

    # message တစ်ခုချင်းစီအတွက် folder သီးသန့် (user အများ တစ်ပြိုင်နက်ပို့ရင် မရောအောင်)
    work_dir = os.path.abspath(f"job_{m.chat.id}_{m.id}")
    os.makedirs(work_dir, exist_ok=True)
    srt_file = os.path.join(work_dir, get_srt_name(m))

    try:
        file_path = await m.download(file_name=work_dir + "/")

        await status.edit_text("⚙️ AI စနစ်က အသံတွေကို စာသားအဖြစ် ပြောင်းလဲနေပါပြီ။ ခေတ္တစောင့်ပေးပါ...")

        # Bot မပိတ်မိအောင် thread သီးသန့်မှာ run ခြင်း
        await asyncio.to_thread(transcribe_to_srt, file_path, srt_file)

        if os.path.exists(srt_file):
            await m.reply_document(srt_file, caption="✅ SRT ဖိုင်ကို အောင်မြင်စွာ ထုတ်လုပ်ပေးပြီးပါပြီ။")
        else:
            await m.reply_text("❌ SRT ဖိုင် ထုတ်လို့မရပါ။")

    except Exception as e:
        await m.reply_text(f"❌ ချို့ယွင်းချက်ရှိနေပါသည်- {str(e)}")
    finally:
        # နေရာလွတ်သက်သာအောင် ဖိုင်များကို ပြန်ဖျက်ခြင်း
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
