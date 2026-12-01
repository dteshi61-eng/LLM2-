# =====================================================================
# LoRA の学習ノートブック（新しいノートブックで使う。提出用・評価用とは別）
# ランタイム: L4（bf16 で学習できる）。Colab の上で実行すること（ルール 6.4）
#
# 流れ:
#   [T0] ライブラリの準備
#   [T1] 設定と学習データの読み込み
#   [T2] モデルの読み込みと LoRA の設定（最初に、層の名前を表示する）
#   [T3] 学習
#   [T4] 統合して保存、fp16 で動くかの確認
#   [T4b] 画像用の設定ファイルを元のモデルから足す
#   [T5-check] 書き込み用トークンの確認（401 が出たとき）
#   [T5-readme] README を作る
#   [T5] Hugging Face にアップロード（非公開）
#   [T6] 自動でランタイムを切る（席を外すとき）
#
# v1 で実際に使った版（980 件、2 エポック、L4 で約 1 時間 50 分）。
#
# シークレットに必要なもの:
#   HF_READ_TOKEN  : 今までと同じ（読み取り）
#   HF_WRITE_TOKEN : 新しく作る（書き込み権限）。モデルのアップロードに使う
# =====================================================================


# ---------------------------------------------------------------------
# [T0 train-setup]
# ---------------------------------------------------------------------
# torchao が入っていると peft の読み込みで失敗するので外す。外したら「セッションを再起動」してから、もう一度このセルを実行する
!pip uninstall -y -q torchao
!pip install -q peft accelerate
import torch, transformers, peft
print("torch", torch.__version__, "/ transformers", transformers.__version__, "/ peft", peft.__version__)
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "なし",
      "/ bf16:", torch.cuda.is_available() and torch.cuda.is_bf16_supported())


# ---------------------------------------------------------------------
# [T1 train-config]
# ---------------------------------------------------------------------
import json, os, random, math, time
from google.colab import drive, userdata
drive.mount("/content/drive")

BASE_MODEL = "Qwen/Qwen3.5-0.8B"
BASE_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
SFT_PATH = "/content/drive/MyDrive/LLM講座最終コンペ_train/lora_data_v1/sft.jsonl"   # [L2] で作ったファイル
OUT_DIR = "/content/lora_v1_merged"            # 統合したモデルの保存先（Colab のディスク）
HF_REPO_ID = "teamre/llm2026-qwen35-lora-v1"   # アップロード先（非公開で作る）

LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LR = 1e-4
EPOCHS = 2
GRAD_ACCUM = 16          # 1件ずつ処理して、16件分の勾配をためて1回更新する
MAX_LEN = 3072           # これより長い例は学習に使わない
VAL_RATIO = 0.05         # 学習の様子を見るために取り分ける割合（評価 v2 とは別）
SEED = 0

HF_READ_TOKEN = userdata.get("HF_READ_TOKEN")
os.environ["HF_TOKEN"] = HF_READ_TOKEN

with open(SFT_PATH, encoding="utf-8") as f:
    RECORDS = [json.loads(l) for l in f]
random.Random(SEED).shuffle(RECORDS)
n_val = max(1, int(len(RECORDS) * VAL_RATIO))
VAL, TRAIN = RECORDS[:n_val], RECORDS[n_val:]
from collections import Counter
print("[T1] 学習 %d 件 / 確認用 %d 件 / 内訳 %s" % (len(TRAIN), len(VAL), dict(Counter(r["source"] for r in RECORDS))))


# ---------------------------------------------------------------------
# [T2 train-model] モデルの読み込みと LoRA
# Qwen3.5 は画像も扱える構造（Qwen3_5ForConditionalGeneration）。
# 提出時に構造を変えないため、画像の部分も含めた元の構造のまま読み込み、言語の部分だけに LoRA をかける
# ---------------------------------------------------------------------
from transformers import AutoTokenizer
from peft import LoraConfig, get_peft_model

tok = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION)
_cls = getattr(transformers, "Qwen3_5ForConditionalGeneration", None)
if _cls is None:
    from transformers import AutoModelForImageTextToText as _cls
model = _cls.from_pretrained(BASE_MODEL, revision=BASE_REVISION, dtype=torch.bfloat16).cuda()
print("[T2] 読み込んだクラス:", type(model).__name__)

# 言語の部分の線形層の名前（末尾）を集める。画像の部分（visual）と出力層は除く
_lin = {n.split(".")[-1] for n, m in model.named_modules()
        if isinstance(m, torch.nn.Linear) and "visual" not in n and "lm_head" not in n}
print("[T2] LoRA をかける層の名前:", sorted(_lin))
TARGET_REGEX = r"^(?!.*visual).*\.(%s)$" % "|".join(sorted(_lin))

model.gradient_checkpointing_enable()
model.enable_input_require_grads()
model.config.use_cache = False
model = get_peft_model(model, LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
                                         target_modules=TARGET_REGEX, task_type="CAUSAL_LM"))
model.print_trainable_parameters()


def encode(rec):
    # 本番の vLLM と同じチャットテンプレート（thinking なし）で入力を作り、答えの部分だけを学習させる
    user = [rec["messages"][0]]
    prompt = tok.apply_chat_template(user, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    target = rec["messages"][1]["content"] + "<|im_end|>"
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    t_ids = tok(target, add_special_tokens=False)["input_ids"]
    ids = p_ids + t_ids
    if len(ids) > MAX_LEN:
        return None
    return {"input_ids": ids, "labels": [-100] * len(p_ids) + t_ids}


TRAIN_ENC = [e for e in (encode(r) for r in TRAIN) if e]
VAL_ENC = [e for e in (encode(r) for r in VAL) if e]
print("[T2] 長さで除いた件数: 学習 %d / 確認用 %d" % (len(TRAIN) - len(TRAIN_ENC), len(VAL) - len(VAL_ENC)))
print("[T2] 入力の長さ（トークン）: 平均 %.0f / 最大 %d" % (
    sum(len(e["input_ids"]) for e in TRAIN_ENC) / max(1, len(TRAIN_ENC)), max(len(e["input_ids"]) for e in TRAIN_ENC)))


# ---------------------------------------------------------------------
# [T3 train-run] 学習
# ---------------------------------------------------------------------
def _loss(e):
    ids = torch.tensor([e["input_ids"]], device="cuda")
    labels = torch.tensor([e["labels"]], device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return model(input_ids=ids, labels=labels).loss


@torch.no_grad()
def val_loss():
    model.eval()
    vals = [_loss(e).item() for e in VAL_ENC]
    model.train()
    return sum(vals) / max(1, len(vals))


opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.0)
total_steps = math.ceil(len(TRAIN_ENC) * EPOCHS / GRAD_ACCUM)
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min(1.0, (s + 1) / max(1, int(total_steps * 0.05))) * max(0.0, 1 - s / max(1, total_steps)))
print("[T3] 更新の回数: %d / 学習前の確認用 loss: %.4f" % (total_steps, val_loss()))

model.train()
rng = random.Random(SEED)
step, t0 = 0, time.time()
for ep in range(EPOCHS):
    order = list(range(len(TRAIN_ENC)))
    rng.shuffle(order)
    acc = 0.0
    for i, idx in enumerate(order):
        loss = _loss(TRAIN_ENC[idx]) / GRAD_ACCUM
        loss.backward()
        acc += loss.item()
        if (i + 1) % GRAD_ACCUM == 0 or i + 1 == len(order):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            step += 1
            if step % 10 == 0:
                print("[T3] ep %d step %d/%d loss %.4f（%.0f 分）" % (ep + 1, step, total_steps, acc, (time.time() - t0) / 60))
            acc = 0.0
    print("[T3] ep %d 終了 / 確認用 loss: %.4f" % (ep + 1, val_loss()))


# ---------------------------------------------------------------------
# [T4 train-merge] LoRA を元の重みに統合して保存し、fp16（T4 と同じ形式）で答えが出るか確かめる
# ---------------------------------------------------------------------
from transformers import AutoProcessor

merged = model.merge_and_unload()
merged.config.use_cache = True
merged.save_pretrained(OUT_DIR, safe_serialization=True)
tok.save_pretrained(OUT_DIR)
AutoProcessor.from_pretrained(BASE_MODEL, revision=BASE_REVISION).save_pretrained(OUT_DIR)   # 画像用の設定とチャットテンプレートも元のまま入れる
print("[T4] 保存した:", sorted(os.listdir(OUT_DIR)))

# fp16 での確認（確認用の例を3件、貪欲に生成して JSON が出るか見る）
test = _cls.from_pretrained(OUT_DIR, dtype=torch.float16).cuda().eval()
for rec in VAL[:3]:
    prompt = tok.apply_chat_template([rec["messages"][0]], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
    out = test.generate(**ids, max_new_tokens=64, do_sample=False)
    pred = tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
    print("[T4] 生成:", pred.strip()[:100], "/ 正解:", rec["messages"][1]["content"])
del test
torch.cuda.empty_cache()


# ---------------------------------------------------------------------
# [T4b train-extra-files] 元のモデルの画像用の設定ファイルを、そのまま追加する（vLLM での読み込みに備えて）
# ---------------------------------------------------------------------
import shutil
from huggingface_hub import hf_hub_download
for _fn in ["preprocessor_config.json", "video_preprocessor_config.json"]:
    shutil.copy(hf_hub_download(BASE_MODEL, _fn, revision=BASE_REVISION), os.path.join(OUT_DIR, _fn))
print("[T4b] 保存したファイル:", sorted(os.listdir(OUT_DIR)))


# ---------------------------------------------------------------------
# [T5-check] 書き込み用のトークンを確かめる（値は表示しない）。[T5] で 401 が出たときに使う
# ---------------------------------------------------------------------
from google.colab import userdata
from huggingface_hub import HfApi
_t = userdata.get("HF_WRITE_TOKEN")
print("長さ:", len(_t), "/ hf_ で始まる:", _t.startswith("hf_"), "/ 前後の空白:", _t != _t.strip())
try:
    _me = HfApi(token=_t.strip()).whoami()
    print("ユーザー名:", _me.get("name"))
    print("権限:", _me.get("auth", {}).get("accessToken", {}).get("role"))
except Exception as e:
    print("認証に失敗:", e)


# ---------------------------------------------------------------------
# [T5-readme] README（ベースモデルと使ったデータの出典・ライセンス。使用可能データセット一覧の書き方に従う）
# ---------------------------------------------------------------------
with open(OUT_DIR + "/README.md", "w", encoding="utf-8") as f:
    f.write("""# %s

Base model: Qwen/Qwen3.5-0.8B (Apache-2.0), revision %s. Fine-tuned with LoRA and merged.

## Training data
- JSQuAD (JGLUE, https://github.com/yahoojapan/JGLUE) is licensed under CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/). Modified: filtered and reformatted for training.
- JaQuAD (https://github.com/SkelterLabsInc/JaQuAD) is licensed under CC BY-SA 3.0 Unported (https://creativecommons.org/licenses/by-sa/3.0/). Modified: filtered and reformatted for training.
- NIILC QA (https://github.com/mynlp/niilc-qa) is licensed under CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/). Modified: filtered and reformatted for training.
- JEMHopQA (https://github.com/aiishii/JEMHopQA) is licensed under CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/). Modified: filtered and reformatted for training.
- Retrieved passages: the course-provided Japanese Wikipedia chunks (CC BY-SA 4.0).
""" % (HF_REPO_ID.split("/")[-1], BASE_REVISION))
print("[T5-readme] README を作った:", sorted(os.listdir(OUT_DIR)))


# ---------------------------------------------------------------------
# [T5 train-upload] Hugging Face に非公開でアップロードする
# 途中で切れても、もう一度実行すれば続きから再開する（upload_large_folder）
# ---------------------------------------------------------------------
api = HfApi(token=userdata.get("HF_WRITE_TOKEN").strip())
api.create_repo(HF_REPO_ID, private=True, exist_ok=True)
api.upload_large_folder(folder_path=OUT_DIR, repo_id=HF_REPO_ID, repo_type="model")
sha = api.model_info(HF_REPO_ID).sha
print("[T5] アップロードした:", HF_REPO_ID)
print("[T5] 提出用ノートブックの GENERATOR に入れる revision:", sha)


# ---------------------------------------------------------------------
# [T6 auto-stop] アップロードを確かめたあと、ランタイムを自動で切ってユニットを節約する（席を外すとき用）
# ---------------------------------------------------------------------
from google.colab import runtime
try:
    ok = any(f.endswith(".safetensors") for f in api.list_repo_files(HF_REPO_ID))
except Exception as e:
    ok = False
    print("[T6] 確認に失敗:", e)
if ok:
    print("[T6] アップロードを確認した（revision: %s）→ ランタイムを切る" % sha)
    runtime.unassign()
else:
    print("[T6] アップロードが確認できないので、切らずに止める")
