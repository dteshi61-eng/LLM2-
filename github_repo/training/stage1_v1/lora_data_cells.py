# =====================================================================
# LoRA の学習データを作るノートブック用のセル（提出用・評価用とは別のノートブックで使う）
#
# やること:
#   使用可能データ（JSQuAD、JaQuAD、NIILC、JEMHopQA）の質問を、今の検索パイプラインに通し、
#   「本番と同じプロンプト（質問＋検索で出た5件の資料）」と「短い正解＋根拠の chunk_id」の組を作る。
#   正解の文字列が5件の資料のどれかに含まれる問題だけを使う（使用可能データセット一覧で推奨されている機械的な絞り込み）。
#
# 準備:
#   1. 提出用ノートブック（run009 の設定）を「ドライブにコピーを保存」して、学習データ用のノートブックを作る
#   2. [step1.1 config] で次の2行を変える
#        WORK_DIR = DRIVE_ROOT + "/LLM講座最終コンペ_train"
#        RUN_ID = "lora_data_v1"
#   3. 下の [L1] を [step1.3 storage] の直後に、[L1b] を [step2.1 data] の直後に、
#      [L2] を [step6.2 validate] → [step7.1 generation-config] の直後に、[L3] を [L2] の直後に置く
#   4. 評価用のセル（[D1]、[E0]〜[E3]）は入れない
#   5. 上から [L2] まで実行する。[step6.3]、[step7.2]、[step8.1]（GPUの解放、LLMの読み込み、回答生成）は実行しない
#
# 評価に使う問題（評価 v2 の JEMHopQA dev と NIILC dev の先頭 100 問）は、学習に入れない。
# =====================================================================


# ---------------------------------------------------------------------
# [L1 lora-questions] 置き場所: [step1.3 storage] の直後
# 使用可能データを取得し、学習用の質問を機械的に抜き出して questions.json に書く
# ---------------------------------------------------------------------
import json, os, glob, random, unicodedata
import xml.etree.ElementTree as ET
from collections import Counter

N_JSQUAD = 800        # JSQuAD train から何問（ランダムに抜き出す）
N_JAQUAD = 300        # JaQuAD train から何問
N_NIILC = 400         # NIILC（dev の 101 問目以降と test）から何問
N_JEMHOP = 1059       # JEMHopQA train から何問（全件は 1,059 問）
SEED = 0              # 抜き出しの乱数（固定して、同じデータを再現できるようにする）
NIILC_EVAL_N = 100    # 評価 v2 で使う NIILC dev の先頭の問題数（学習から外す）

if "LLM講座最終コンペ_train" not in WORK_DIR:
    raise RuntimeError("WORK_DIR が学習データ用のフォルダになっていない: " + WORK_DIR)

# 取得（使用可能データセット一覧に書かれた取得元から）
_DL = "/content/lora_src"
os.makedirs(_DL, exist_ok=True)
if not os.path.isfile(_DL + "/jsquad-train-v1.3.json"):
    get_ipython().system("wget -q -O " + _DL + "/jsquad-train-v1.3.json "
                         "https://raw.githubusercontent.com/yahoojapan/JGLUE/main/datasets/jsquad-v1.3/train-v1.3.json")
for _url, _dir in [("https://github.com/SkelterLabsInc/JaQuAD", "/content/JaQuAD"),
                   ("https://github.com/aiishii/JEMHopQA", "/content/JEMHopQA"),
                   ("https://github.com/mynlp/niilc-qa", "/content/niilc-qa")]:
    if not os.path.isdir(_dir):
        get_ipython().system("git clone -q --depth 1 %s %s" % (_url, _dir))


def norm(s):
    # 比較用の正規化: 全角半角をそろえ、空白と前後の記号を除く
    s = unicodedata.normalize("NFKC", s or "")
    s = "".join(s.split())
    return s.strip("。、．，.,「」『』()（）")


def usable_answer(a):
    # 文字列一致で探せる答えだけ残す（短すぎるもの、長すぎるもの、はい/いいえ は除く）。機械的な絞り込み
    n = norm(a)
    return 2 <= len(n) <= 30 and n.upper() not in {"YES", "NO"} and n not in {"はい", "いいえ"}


def read_squad(paths):
    # SQuAD 形式（JSQuAD、JaQuAD）から (質問, [答え]) を読む
    out = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
        for art in data.get("data", []):
            for para in art.get("paragraphs", []):
                for qa in para.get("qas", []):
                    if qa.get("is_impossible"):
                        continue
                    answers = [a["text"] for a in qa.get("answers", []) if isinstance(a.get("text"), str)]
                    answers = [a for a in dict.fromkeys(answers) if usable_answer(a)]
                    if qa.get("question") and answers:
                        out.append((qa["question"].strip(), answers))
    return out


def read_niilc(path):
    # NIILC の XML から (質問, [答え]) を読む（評価 v2 の [D1] と同じ読み方）
    root = ET.parse(path).getroot()
    tag = lambda el: el.tag.split("}")[-1].lower()
    qtags, atags = {"text", "question", "q"}, {"answer", "a"}
    recs = [el for el in root.iter() if el is not root
            and any(tag(ch) in qtags and (ch.text or "").strip() for ch in el)
            and any(tag(d) in atags for d in el.iter() if d is not el)]
    out = []
    for el in recs:
        q = next((ch.text or "").strip() for ch in el if tag(ch) in qtags and (ch.text or "").strip())
        answers = [d.text.strip() for d in el.iter() if d is not el and tag(d) in atags and (d.text or "").strip()]
        answers = [a for a in dict.fromkeys(answers) if usable_answer(a)]
        if answers:
            out.append((q, answers))
    return out


def read_jemhop(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    out = []
    for r in data:
        ans = r.get("answer")
        answers = [a for a in ([ans] if isinstance(ans, str) else list(ans or [])) if isinstance(a, str) and usable_answer(a)]
        if r.get("question") and answers:
            out.append((r["question"].strip(), answers))
    return out


rng = random.Random(SEED)
_pools = {
    "jsquad": read_squad([_DL + "/jsquad-train-v1.3.json"]),
    "jaquad": read_squad(sorted(glob.glob("/content/JaQuAD/data/train/jaquad_train_*.json"))),
    "niilc": read_niilc("/content/niilc-qa/data/NIILC-ECQA2015_dev.xml")[NIILC_EVAL_N:]
             + read_niilc("/content/niilc-qa/data/NIILC-ECQA2015_test.xml"),
    "jemhop": read_jemhop("/content/JEMHopQA/corpus_ver1.2/train_ver1.2.json"),
}
_want = {"jsquad": N_JSQUAD, "jaquad": N_JAQUAD, "niilc": N_NIILC, "jemhop": N_JEMHOP}

TRAIN_QS = []
_seen_q = set()
for src, pool in _pools.items():
    pool = [x for x in pool if x[0] not in _seen_q]
    picked = rng.sample(pool, min(_want[src], len(pool)))
    for q, answers in picked:
        _seen_q.add(q)
        TRAIN_QS.append({"x_id": "x%05d" % (len(TRAIN_QS) + 1), "question": q, "answers": answers, "source": src})

os.makedirs(WORK_DIR, exist_ok=True)
with open(WORK_DIR + "/questions.json", "w", encoding="utf-8") as f:
    json.dump([{"q_id": t["x_id"], "question": t["question"]} for t in TRAIN_QS], f, ensure_ascii=False, indent=1)
print("[L1] 読み込んだ件数:", {k: len(v) for k, v in _pools.items()})
print("[L1] 学習用の質問 %d 問 / 内訳: %s" % (len(TRAIN_QS), dict(Counter(t["source"] for t in TRAIN_QS))))


# ---------------------------------------------------------------------
# [L1b lora-guard] 置き場所: [step2.1 data] の直後
# 本番の質問を読み込んでいないか確かめる（学習用の ID は x で始まる）
# ---------------------------------------------------------------------
_ids = [q["q_id"] for q in TARGET_QUESTIONS]
if len(_ids) != len(TRAIN_QS) or not all(i.startswith("x") for i in _ids):
    raise RuntimeError("学習用ではない質問を読み込んでいる。セッションを再起動して、上から順に実行し直すこと")
print("[L1b] 学習用の質問 %d 問を読み込んでいる。OK" % len(_ids))


# ---------------------------------------------------------------------
# [L2 lora-build] 置き場所: [step6.2 validate] → [step7.1 generation-config] の直後
# （answer_prompt を使うので、[step7.1] だけ実行してから。[step6.3] 以降は実行しない）
# 検索結果から学習データ（本番と同じプロンプト → 正解の JSON）を作り、Drive に保存する
# ラベルの質を上げるため、根拠があいまいな問題は外す（機械的な絞り込み）
# ---------------------------------------------------------------------
MIN_ANSWER_LEN = 3        # これより短い答えは、たまたま一致しやすいので外す
MAX_HIT_CHUNKS = 2        # 答えを含む資料がこれより多い問題は、根拠があいまいなので外す

_by_id = {t["x_id"]: t for t in TRAIN_QS}
records, _drop = [], Counter()
for item in generation_inputs:
    t = _by_id[item["q_id"]]
    ctx = item["contexts"]
    answers = [a for a in t["answers"] if len(norm(a)) >= MIN_ANSWER_LEN]
    if not answers:
        _drop["答えが短い"] += 1
        continue
    # 答えを含む資料を、資料の並び順（リランカーの順位）で集める
    hits = []
    for c in ctx:
        body = norm(c["text"])
        a = next((a for a in answers if norm(a) in body), None)
        if a:
            hits.append((a, c["chunk_id"]))
    if not hits:
        _drop["答えが資料にない"] += 1
        continue
    if len(hits) > MAX_HIT_CHUNKS:
        _drop["根拠があいまい"] += 1
        continue
    answer, cid = hits[0]   # 一番上位の資料を根拠にする
    records.append({
        "x_id": t["x_id"], "source": t["source"],
        "messages": [
            {"role": "user", "content": answer_prompt(t["question"], ctx)},
            {"role": "assistant", "content": json.dumps({"answer": answer, "chunk_id": cid}, ensure_ascii=False)},
        ],
    })

_out = WORK_DIR + "/" + RUN_ID + "/sft.jsonl"
os.makedirs(os.path.dirname(_out), exist_ok=True)
with open(_out, "w", encoding="utf-8") as f:
    for r in records:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("[L2] 学習データ %d 件を保存した: %s" % (len(records), _out))
print("[L2] 残った件数:", dict(Counter(r["source"] for r in records)))
print("[L2] 外した理由と件数:", dict(_drop))


# ---------------------------------------------------------------------
# [L3 auto-stop] 置き場所: [L2] の直後（席を外すとき用）
# 学習データを保存したあと、ランタイムを自動で切ってユニットを節約する
# ---------------------------------------------------------------------
from google.colab import runtime
_out = WORK_DIR + "/" + RUN_ID + "/sft.jsonl"
if os.path.isfile(_out) and os.path.getsize(_out) > 0:
    print("[L3] 保存を確認した:", _out, "→ ランタイムを切る")
    runtime.unassign()
else:
    print("[L3] 保存が確認できないので、切らずに止める")
