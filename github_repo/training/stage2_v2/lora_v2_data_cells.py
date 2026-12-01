# =====================================================================
# LoRA v2 の学習データを作るノートブック用のセル
#
# v2 の方針（評価の167問の結果から）:
#   ・資料は8件（1段目6件＋2段目2件）。8件にすると答えが届く割合が +4.8 ポイント。読み手を8件で学習させて、届いた分を答えに変える
#   ・検索は本番と同じ: 再検索（[step5.5]）＋実体の取りこぼし対策（[step5.6]、アイデアコンペ16番）
#   ・二段の質問を増やす（JEMHopQA は使える問題を全部）
#   ・評価用の問題（JEMHopQA dev、NIILC dev の先頭100問）は入れない
#
# 準備:
#   1. 提出用ノートブック（run011 のもの。[step7.1] と [step5.5] が [step5.4] の直後にあるもの）を「ドライブにコピーを保存」する
#   2. [step1.1 config] で次の5行を変える
#        WORK_DIR = DRIVE_ROOT + "/LLM講座最終コンペ_train"
#        RUN_ID = "lora_data_v2"
#        QUESTION_LIMIT = None
#        RERANKER_NAME = "ruri"
#        CONTEXT_TOP_K = 8
#   3. セルを足す
#        [L1v2]  … [step1.3 storage] の直後
#        [L1b]   … [step2.1 data] の直後
#        [step5.6 entity-cover] … [step5.5 llm-bridge] の直後（本番のノートブックにも同じものを入れる）
#        [L2v2]  … [step6.2 validate] の直後
#        [L3]    … [L2v2] の直後（席を外すとき用）
#   4. [step6.3]、[step7.2]、[step8.1] は実行しない（回答の生成はしない）。ランタイムは T4
#   5. 見込み: 約2,000問で 2.5〜3時間
# =====================================================================


# ---------------------------------------------------------------------
# [L1v2 lora-questions-v2] 置き場所: [step1.3 storage] の直後
# ---------------------------------------------------------------------
import json, os, glob, random, shutil, unicodedata
import xml.etree.ElementTree as ET
from collections import Counter

N_JSQUAD = 700        # JSQuAD train から何問
N_JAQUAD = 300        # JaQuAD train から何問
N_NIILC = 300         # NIILC（dev の 101 問目以降と test）から何問
N_JEMHOP = 1059       # JEMHopQA train（使える問題は全部。二段の質問を増やすため）
SEED = 200            # v1（0）、リランカー（100）とは別の乱数
NIILC_EVAL_N = 100    # 評価で使う NIILC dev の先頭の問題数（学習から外す）

if "LLM講座最終コンペ_train" not in WORK_DIR:
    raise RuntimeError("WORK_DIR が学習データ用のフォルダになっていない: " + WORK_DIR)
if CONTEXT_TOP_K != 8:
    raise RuntimeError("v2 は資料8件で学習する。[step1.1] の CONTEXT_TOP_K を 8 にすること（今: %d）" % CONTEXT_TOP_K)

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

os.makedirs(WORK_DIR + "/" + RUN_ID, exist_ok=True)
_qpath = WORK_DIR + "/questions.json"
if os.path.isfile(_qpath):
    shutil.copy(_qpath, WORK_DIR + "/questions_before_" + RUN_ID + ".json")
with open(_qpath, "w", encoding="utf-8") as f:
    json.dump([{"q_id": t["x_id"], "question": t["question"]} for t in TRAIN_QS], f, ensure_ascii=False, indent=1)
with open(WORK_DIR + "/" + RUN_ID + "/questions_used.json", "w", encoding="utf-8") as f:
    json.dump(TRAIN_QS, f, ensure_ascii=False, indent=1)
print("[L1v2] 読み込んだ件数:", {k: len(v) for k, v in _pools.items()})
print("[L1v2] 学習用の質問 %d 問 / 内訳: %s" % (len(TRAIN_QS), dict(Counter(t["source"] for t in TRAIN_QS))))


# ---------------------------------------------------------------------
# [L1b lora-guard] 置き場所: [step2.1 data] の直後
# ---------------------------------------------------------------------
_ids = [q["q_id"] for q in TARGET_QUESTIONS]
if len(_ids) != len(TRAIN_QS) or not all(i.startswith("x") for i in _ids):
    raise RuntimeError("学習用ではない質問を読み込んでいる。セッションを再起動して、上から順に実行し直すこと")
print("[L1b] 学習用の質問 %d 問を読み込んでいる。OK" % len(_ids))


# ---------------------------------------------------------------------
# [step5.6 entity-cover] 質問に出てくる実体の記事が渡す資料に1件もないとき、その記事の最上位チャンクを1段目の最下位の枠と入れ替える
# （アイデアコンペの16番。評価の167問で +1.8 ポイント、悪くした問題なし）
# 置き場所: [step5.5 llm-bridge] の直後、[step6.1] の前。LoRA v2 の学習データ用と、本番用の両方で同じものを使う
# 最後の行で retrieve を差し替えるので、[step6.1] はそのままでよい
if "retrieve_llm_bridge" not in globals():
    raise RuntimeError("[step5.5 llm-bridge] を先に実行すること")
_step56_base = retrieve_llm_bridge     # 基準は [step5.5] の検索（retrieve を差し替えても、ここは変わらない）
# [IDEA-16 entity-cover] 質問に出てくる記事名（別名含む）の記事が、渡す5件に1件も入っていないとき、
#   その記事のチャンクを「記事名＋質問」で採点した最上位1件を、1段目の最下位の枠と入れ替える（集合被覆）。2段目の枠は動かさない。
#   比べる質問（idea07 の担当）は対象外。短い・一般的な名前（1〜2文字、「日本」「年」など）は使わない。該当しなければ retrieve(query) のまま。
# 置き場所: 評価ノートブックの [step5.5 llm-bridge] の直後、[step6.1] の前
# 根拠: 集合被覆（カバレッジ最大化）の考え方。質問中の実体が5件に1つも出ないと、読み手はその実体について何も知らずに答えることになる
#       （取りこぼしの頻度は推定。Colab で要確認）。
# 増える時間の見込み（T4、301 問）: 約 1 分（取りこぼした質問だけ、記事1〜2本・最大60チャンクのリランク1〜2回。モデルの新規読み込みなし）

import re as _idea16_re
import time as _idea16_time
import unicodedata as _idea16_uni

# ---- 設定値 ----
_IDEA16_ENABLED = True           # False にすると retrieve(query) と完全に同じ
_IDEA16_MIN_NAME_LEN = 3         # 照合に使う名前の最短の長さ（1〜2文字は除く）
_IDEA16_MAX_NAME_LEN = 30        # 質問中で照合する名前の最大文字数
_IDEA16_MAX_ENTITIES = 3         # 取りこぼしを調べる実体の数の上限（質問中の出現順）
_IDEA16_AIDS_PER_NAME = 2        # 同じ名前が複数の記事を指すとき、調べる記事数の上限
_IDEA16_MAX_CHUNKS = 60          # 1記事から採点するチャンク数の上限（先頭から）
_IDEA16_MAX_SWAPS = 1            # 入れ替える件数の上限（1段目の最下位の枠だけを使う）
# 一般語（質問に出ても実体とみなさない）
_IDEA16_STOP = {"日本", "世界", "日本語", "英語", "日本人", "アメリカ", "年", "月", "日", "人物", "作品", "映画", "小説",
                "漫画", "テレビ", "時代", "場所", "名前", "言葉", "国", "都市", "会社", "企業", "大学", "学校", "地域",
                "人口", "面積", "首都", "最初", "最後", "現在", "以下", "以上", "出身", "出身地", "生まれ", "誕生"}
# 数字・年月日・かなだけの短い名前は一般語として除く
_IDEA16_GENERIC = _idea16_re.compile(r"^[0-9０-９〇一二三四五六七八九十百千万年月日世紀第号回番]+$|^[ぁ-ゖー]{1,4}$")
# 比べる質問の目印（idea07 の担当なので、これに当たり実体が2つ以上なら何もしない）
_IDEA16_COMPARE = _idea16_re.compile(
    r"どちら|どっち|いずれ|どれ|同じ|違う|異なる|共通|先に|後に|早く|遅く|"
    r"長い|短い|高い|低い|多い|少ない|大きい|小さい|新しい|古い|年上|年下|より")

_idea16_t0 = _idea16_time.time()


def _idea16_ok_name(name):
    return (len(name) >= _IDEA16_MIN_NAME_LEN and name not in _IDEA16_STOP
            and not _IDEA16_GENERIC.match(name))


def _idea16_entities(query):
    # 質問中に出てくる記事名（長いものを優先、重ならない）を [(開始, 名前, 記事IDのリスト)] で出現順に返す
    n = len(query)
    spans = []
    for i in range(n):
        for j in range(min(n, i + _IDEA16_MAX_NAME_LEN), i + _IDEA16_MIN_NAME_LEN - 1, -1):
            name = query[i:j]
            aids = _ALIAS_MAP.get(name)
            if aids and _idea16_ok_name(name):
                spans.append((i, j, name, list(aids)))
    spans.sort(key=lambda s: (-(s[1] - s[0]), s[0]))
    taken, used = [], [False] * n
    for s in spans:
        if not any(used[s[0]:s[1]]):
            taken.append(s)
            for k in range(s[0], s[1]):
                used[k] = True
    taken.sort(key=lambda s: s[0])
    return [(s[0], s[2], s[3]) for s in taken]


def _idea16_best_for(aids, query, exclude):
    # 記事（複数なら合わせて）のチャンクを「記事名＋質問」で採点した最上位 (chunk, score)。なければ None
    best = None
    for aid in aids[:_IDEA16_AIDS_PER_NAME]:
        ids = [cid for cid in article_chunk_ids(aid)[:_IDEA16_MAX_CHUNKS] if cid not in exclude]
        chunks = get_chunks(ids)
        if not chunks:
            continue
        ranked = _rerank(ARTICLE_TITLES[aid] + " " + query, chunks)
        if ranked and (best is None or ranked[0][1] > best[1]):
            best = ranked[0]
    return best


def retrieve_idea16(query):
    base = _step56_base(query)
    if not _IDEA16_ENABLED or not base:
        return base
    try:
        q = _idea16_uni.normalize("NFKC", query or "").strip()
        ents = _idea16_entities(q)[:_IDEA16_MAX_ENTITIES]
        if not ents:
            return base
        if len(ents) >= 2 and _IDEA16_COMPARE.search(q):
            return base                      # 比べる質問は idea07 の担当
        base_aids = {int(CHUNK_ARTICLE[c["chunk_id"]]) for c in base}
        base_ids = {c["chunk_id"] for c in base}
        missing = [(name, aids) for _, name, aids in ents if not (set(aids) & base_aids)]
        if not missing:
            return base
        n1 = max(CONTEXT_TOP_K - HOP2_SLOTS, 1)      # 1段目の枠の数（残りが2段目の枠）
        slot = min(n1, len(base)) - 1                 # 1段目の最下位の枠
        cands = []
        for name, aids in missing:
            b = _idea16_best_for(aids, q, base_ids)
            if b is not None:
                cands.append(b)
        if not cands:
            return base
        cands.sort(key=lambda x: (-x[1], x[0]["chunk_id"]))
        out = list(base)
        for k, (c, _) in enumerate(cands[:_IDEA16_MAX_SWAPS]):
            pos = slot - k
            if pos < 0:
                break
            out[pos] = {"chunk_id": c["chunk_id"], "title": c["title"], "text": c["text"]}
        return out[:CONTEXT_TOP_K]
    except Exception:
        return base

retrieve = retrieve_idea16       # [step6.1 retrieval] はこの retrieve を呼ぶ
print("[step5.6 entity-cover] 有効（%.0f s）" % (_idea16_time.time() - _idea16_t0))


# ---------------------------------------------------------------------
# [L2v2 lora-build-v2] 置き場所: [step6.2 validate] の直後
# 検索結果（8件）から学習データ（本番と同じプロンプト → 正解の JSON）を作り、Drive に保存する
# ---------------------------------------------------------------------
MIN_ANSWER_LEN = 3        # これより短い答えは、たまたま一致しやすいので外す
MAX_HIT_CHUNKS = 3        # 答えを含む資料がこれより多い問題は、根拠があいまいなので外す（8件なので v1 の2より少しゆるめる）

_by_id = {t["x_id"]: t for t in TRAIN_QS}
records, _drop = [], Counter()
for item in generation_inputs:
    t = _by_id[item["q_id"]]
    ctx = item["contexts"]
    answers = [a for a in t["answers"] if len(norm(a)) >= MIN_ANSWER_LEN]
    if not answers:
        _drop["答えが短い"] += 1
        continue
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
    answer, cid = hits[0]
    records.append({
        "x_id": t["x_id"], "source": t["source"], "n_ctx": len(ctx),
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
print("[L2v2] 学習データ %d 件を保存した: %s" % (len(records), _out))
print("[L2v2] 残った件数:", dict(Counter(r["source"] for r in records)))
print("[L2v2] 外した理由と件数:", dict(_drop))
print("[L2v2] 資料の件数:", dict(Counter(r["n_ctx"] for r in records)))


# ---------------------------------------------------------------------
# [L3 auto-stop] 置き場所: [L2v2] の直後（席を外すとき用）
# ---------------------------------------------------------------------
from google.colab import runtime
if os.path.isfile(_out) and os.path.getsize(_out) > 0:
    print("[L3] 保存を確認した:", _out, "→ ランタイムを切る")
    runtime.unassign()
else:
    print("[L3] 保存が確認できないので、切らずに止める")
