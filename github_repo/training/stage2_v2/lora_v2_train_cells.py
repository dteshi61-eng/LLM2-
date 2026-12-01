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
# v2 用（v1 から続けて学習。資料8件、1 エポック）。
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
import torch, transformers
import json, os, random, math, time
from google.colab import drive, userdata
drive.mount("/content/drive")

# v2: v1（Qwen3.5-0.8B に LoRA を統合したもの）を出発点にして、8件の資料のデータで続けて学習する
BASE_MODEL = "teamre/llm2026-qwen35-lora-v1"
BASE_REVISION = "4d15d3b4afdbc7e91109528d026af6d21e70e4d8"
ORIG_MODEL = "Qwen/Qwen3.5-0.8B"                # 画像用の設定ファイルは元のモデルから取る
ORIG_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
SFT_PATH = "/content/drive/MyDrive/LLM講座最終コンペ_train/lora_data_v2/sft.jsonl"   # [L2v2] で作ったファイル
OUT_DIR = "/content/lora_v2_merged"            # 統合したモデルの保存先（Colab のディスク）
HF_REPO_ID = "teamre/llm2026-qwen35-lora-v2"   # アップロード先（非公開で作る）

LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LR = 5e-5                # v1 から続けて学習するので、v1（1e-4）の半分
EPOCHS = 2               # エポックごとに確認用 loss を測り、良かった方を残す（[T3]・[T4]）
GRAD_ACCUM = 16          # 1件ずつ処理して、16件分の勾配をためて1回更新する
MAX_LEN = 7168           # 資料8件なので v1（3072）より長くする。これより長い例は学習に使わない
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
# [T3 train-run] 学習（途中で切れても続きから再開できる）
# 10 回の更新ごとに、途中の状態（LoRA の重み・最適化の状態・どこまで進んだか）を Drive に保存する。
# ランタイムが切れたら: [T0] → [T1] → [T2] → [T3] をもう一度実行すれば、保存したところから続きを学習する。
# エポックごとに確認用 loss を測り、LoRA の重みを ep1.pt、ep2.pt として保存する（[T4] で良かった方を使う）。
# ---------------------------------------------------------------------
from peft import get_peft_model_state_dict, set_peft_model_state_dict

CKPT_DIR = "/content/drive/MyDrive/LLM講座最終コンペ_train/" + os.path.basename(OUT_DIR) + "_ckpt"
CKPT_EVERY = 10          # 何回の更新ごとに途中の状態を保存するか
os.makedirs(CKPT_DIR, exist_ok=True)
_ckpt = CKPT_DIR + "/last.pt"


def _loss(e):
    # 答えの部分（と <|im_end|>）だけの確率を計算する。プロンプト全体の確率は計算しない（メモリと時間の節約）
    ids = torch.tensor([e["input_ids"]], device="cuda")
    n_t = sum(1 for x in e["labels"] if x != -100)        # 答えのトークン数
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(input_ids=ids, logits_to_keep=n_t + 1).logits
    logits = logits[:, :-1].float()                        # 位置 p の出力が、次の位置 p+1 の語を予測する
    target = ids[:, -n_t:]
    return torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), target.reshape(-1))


@torch.no_grad()
def val_loss():
    model.eval()
    vals = [_loss(e).item() for e in VAL_ENC]
    model.train()
    return sum(vals) / max(1, len(vals))


opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.0)
steps_per_ep = math.ceil(len(TRAIN_ENC) / GRAD_ACCUM)
total_steps = steps_per_ep * EPOCHS
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min(1.0, (s + 1) / max(1, int(total_steps * 0.05))) * max(0.0, 1 - s / max(1, total_steps)))
STATE = {"step": 0, "ep": 0, "i": 0, "vals": {}}


def save_ckpt():
    torch.save({"adapter": get_peft_model_state_dict(model), "opt": opt.state_dict(),
                "sched": sched.state_dict(), "state": STATE}, _ckpt + ".tmp")
    os.replace(_ckpt + ".tmp", _ckpt)        # 書き込みの途中で切れても、前の保存が壊れないように


if os.path.isfile(_ckpt):
    _d = torch.load(_ckpt, map_location="cpu", weights_only=False)
    set_peft_model_state_dict(model, _d["adapter"])
    opt.load_state_dict(_d["opt"])
    sched.load_state_dict(_d["sched"])
    STATE = _d["state"]
    print("[T3] 保存したところから再開する: ep %d の %d 件目 / 更新 %d / %d 回" % (STATE["ep"] + 1, STATE["i"], STATE["step"], total_steps))
else:
    print("[T3] 更新の回数: %d（1エポック %d 回）/ 学習前の確認用 loss: %.4f" % (total_steps, steps_per_ep, val_loss()))

model.train()
t0 = time.time()
for ep in range(STATE["ep"], EPOCHS):
    order = list(range(len(TRAIN_ENC)))
    random.Random(SEED + ep).shuffle(order)      # エポックごとに決まった順番（再開しても同じ順番になる）
    start = STATE["i"] if ep == STATE["ep"] else 0
    acc = 0.0
    for i in range(start, len(order)):
        loss = _loss(TRAIN_ENC[order[i]]) / GRAD_ACCUM
        loss.backward()
        acc += loss.item()
        if (i + 1) % GRAD_ACCUM == 0 or i + 1 == len(order):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            STATE.update(step=STATE["step"] + 1, ep=ep, i=i + 1)
            if STATE["step"] % CKPT_EVERY == 0:
                save_ckpt()
                print("[T3] ep %d 更新 %d/%d loss %.4f（%.0f 分）保存した" % (ep + 1, STATE["step"], total_steps, acc, (time.time() - t0) / 60))
            acc = 0.0
    v = val_loss()
    STATE["vals"][ep + 1] = v
    torch.save(get_peft_model_state_dict(model), "%s/ep%d.pt" % (CKPT_DIR, ep + 1))
    STATE.update(ep=ep + 1, i=0)
    save_ckpt()
    print("[T3] ep %d 終了 / 確認用 loss: %.4f（LoRA の重みを ep%d.pt に保存した）" % (ep + 1, v, ep + 1))

BEST_EP = min(STATE["vals"], key=STATE["vals"].get)
print("[T3] 確認用 loss:", {k: round(v, 4) for k, v in STATE["vals"].items()}, "→ ep%d を使う" % BEST_EP)


# ---------------------------------------------------------------------
# [T4 train-merge] LoRA を元の重みに統合して保存し、fp16（T4 と同じ形式）で答えが出るか確かめる
# ---------------------------------------------------------------------
from transformers import AutoProcessor

# [T3] で確認用 loss が一番低かったエポックの LoRA の重みに戻してから統合する
set_peft_model_state_dict(model, torch.load("%s/ep%d.pt" % (CKPT_DIR, BEST_EP), map_location="cpu", weights_only=False))
print("[T4] ep%d の重みで統合する" % BEST_EP)
merged = model.merge_and_unload()
merged.config.use_cache = True
merged.save_pretrained(OUT_DIR, safe_serialization=True)
tok.save_pretrained(OUT_DIR)
AutoProcessor.from_pretrained(ORIG_MODEL, revision=ORIG_REVISION).save_pretrained(OUT_DIR)   # 画像用の設定とチャットテンプレートも元のまま入れる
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
    shutil.copy(hf_hub_download(ORIG_MODEL, _fn, revision=ORIG_REVISION), os.path.join(OUT_DIR, _fn))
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

Base model: Qwen/Qwen3.5-0.8B (Apache-2.0), revision 2fc06364715b967f1860aea9cf38778875588b17.
Fine-tuned in two stages with LoRA (each merged): teamre/llm2026-qwen35-lora-v1 (revision %s), then this model.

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
