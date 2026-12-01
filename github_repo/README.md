# LLM講座2 2026 最終課題 RAG コンペ — 提出コードと学習コード

- 最終スコア: **0.64452**（提出 `run027`）
- 回答モデル: [`teamre/llm2026-qwen35-lora-v8`](https://huggingface.co/teamre/llm2026-qwen35-lora-v8)（revision `f751a63724de4e48ddb9cb862663081832e6aceb`）
- ベースモデル: Qwen/Qwen3.5-0.8B（Apache-2.0、revision `2fc06364715b967f1860aea9cf38778875588b17`）

## フォルダ構成

```
submission/
  run027.ipynb              提出時に使用した検索・推論コード（Google Colab、T4、ランタイム 2026.07）
training/                   回答モデルの学習用コード（段階ごと。v1 → v2 → v3 → v3e2 → v8）
  stage1_v1/                v1: JSQuAD・JaQuAD・NIILC・JEMHopQA の質問を検索の流れに通して SFT（Qwen3.5-0.8B から）。Colab のセルを .py にまとめたもの
  stage2_v2/                v2: 資料 8 件・再検索を入れた検索の流れで作り直したデータで、v1 から続けて SFT（.py）
  stage3_v3/                v3: データ作り（二段・はい/いいえ・橋渡しの練習を追加）と学習（v2 から）
  stage4_v3e2/              v3e2: v3 の学習の 2 エポック目（v3 の途中保存から再開）
  stage5_v4_data/           v4 のデータ作り。v4 のモデルは使っていないが、ここで作った資料の一部（二段・橋渡しの練習）を v8 の復習データに使った
  stage6_v8/                v8（最終モデル）:
    qw.ipynb                  ① 問いを書くモデル（Qwen3.5-0.8B の LoRA）を学習し、配布チャンクから質問を合成する
    v8_data.ipynb             ② 合成した質問を選り分け、本番と同じ検索の流れに通して学習データにする
    v8_train.ipynb            ③ v3e2 から SFT して v8 を作り、Hugging Face に上げる
```

各ノートブックの1行目のコメント（`# [step1.1 config]` など）がセルの名前で、上から順に実行する。

## 提出コード（submission/run027.ipynb）の流れ

運営配布のベースラインに、セルを足して検索を変えたもの（回答生成のセル [step7.2]・[step8.1] は変更していない）。

1. **1段目の検索**: BM25（SudachiPy、検索語は名詞だけ）と Ruri-v3 の埋め込み検索を各 300 件 → RRF（k=60）で混ぜて上位 150 件
2. **記事ファースト**: 検索上位を記事ごとに集計し、当たりの記事のチャンクを候補に足す
3. **リランク**: cl-nagoya/ruri-v3-reranker-310m
4. **リンクたどり**（[step5.4]）: 上位の資料の本文に出てくる記事名から2つ目の記事を選び、2段目の枠（3枠）に入れる
5. **LLM の橋渡し**（[step5.5]）: 質問を「前半の〜は後半」に分け、回答モデルに「前半とは？」を答えさせ、その名前で再検索・リランク
6. **実体の取りこぼし対策**（[step5.6]）: 質問に出てくる記事が資料にないとき、その記事の最上位チャンクを入れる
7. **先頭の選び方**（[step5.7b]）: 橋渡しを使わなかった質問は、質問と言葉が一番重なるチャンクを先頭に置く
8. **回答**: 回答モデル v8 が資料 8 件を読み、temperature 0、JSON（answer と chunk_id）で答える

## 再現の手順

### 必要なもの
- Google Colab（推論は T4、学習は L4 か A100）
- Colab のシークレット: `HF_READ_TOKEN`（データセットとモデルの取得）、学習でアップロードする場合は `HF_WRITE_TOKEN`
- Hugging Face で配布データセット `bumbuboon/llm-course-final-2026` の利用条件に同意しておく
- 作業用の Google Drive のフォルダ: 推論は `LLM講座最終コンペ_work`、学習は `LLM講座最終コンペ_train`（ノートブックの中で指定）

### 推論（提出ファイルの作成）
1. `submission/run027.ipynb` を Colab で開き、ランタイムを T4（ランタイムのバージョン 2026.07）にする
2. 上から順に実行する（[step0.1] のあとにランタイムの再起動が必要なことがある）
3. Drive の `LLM講座最終コンペ_work/run027/submission.json` が提出ファイル

注: 普通の T4（メモリ約 13GB）では、vLLM を起動する [step5.5] と [step7.2] でメモリが少なめになる。落ちた場合はハイメモリのランタイムで実行する。

### 学習（最終モデル v8 まで）
| 段階 | ノートブック | 出発点 | 主な学習データ |
|---|---|---|---|
| v1 | `stage1_v1/` | Qwen3.5-0.8B | JSQuAD・JaQuAD・NIILC・JEMHopQA を検索の流れに通したもの（学習率 1e-4、2 エポック） |
| v2 | `stage2_v2/` | v1 | 同上を、資料 8 件・再検索ありの流れで作り直したもの（学習率 5e-5） |
| v3 / v3e2 | `stage3_v3/`・`stage4_v3e2/` | v2 | ＋ JSQuAD・JaQuAD の追加分、JEMHopQA のはい/いいえ、配布チャンクから規則で作った二段の問い、橋渡しの練習（学習率 5e-5、v3e2 は 2 エポック目） |
| v4 データ | `stage5_v4_data/` | — | v8 の復習データの一部 |
| **v8** | `stage6_v8/` | v3e2 | 問いを書くモデルで配布チャンクから合成した質問 4,000 件＋復習 1,670 件 |

v8 の作り方（`stage6_v8/`）:
1. `qw.ipynb`: JSQuAD・JaQuAD の train から「段落 → 質問と答え」2,400 件で、Qwen3.5-0.8B に LoRA（r=16、学習率 1e-4、1 エポック）をかけて「問いを書くモデル」を作る。配布チャンク 16,000 件（1記事1チャンク）から質問と答えを生成する（temperature 0.8、top_p 0.95）。生成の入力はチャンクだけ
2. `v8_data.ipynb`: 規則による選り分け（答えがチャンクにある、質問に記事の題名がある、疑問詞がある、答えの型が合う など）→ 本番と同じ検索の流れに通す → 質問を作った元のチャンクが資料8件に入っているものを学習例にする（根拠 = 元のチャンク）
3. `v8_train.ipynb`: v3e2 から SFT（LoRA r=16、alpha=32、dropout 0.05、学習率 3e-5、1 エポック、16 件で1回の更新、4件ずつまとめて計算、答えの値のトークンの損失を 2 倍）→ マージして Hugging Face に上げる

学習のノートブックは、Drive に保存した途中の状態から再開できる（データ作りは 100 問ごと、学習は 10 回の更新ごとに保存）。

## 使用したデータとライセンス

すべて講座の「使用可能データセット一覧」に載っているもの。dev は評価にだけ使い、学習には使っていない。

- JSQuAD（JGLUE、https://github.com/yahoojapan/JGLUE）— CC BY-SA 4.0
- JaQuAD（https://github.com/SkelterLabsInc/JaQuAD）— CC BY-SA 3.0 Unported
- NIILC QA（https://github.com/mynlp/niilc-qa）— CC BY-SA 4.0
- JEMHopQA（https://github.com/aiishii/JEMHopQA）— CC BY-SA 4.0
- AutoWikiQA（cl-nagoya/auto-wiki-qa）— CC BY-SA 4.0（規則で二段の問いを作るのに使用）
- 配布チャンク（日本語 Wikipedia 由来）— CC BY-SA 4.0

データセット本体・配布チャンク・本番の質問はこのリポジトリに含めていない（各ノートブックが取得元から取得する）。

## ライセンス

このリポジトリのコードは、講座で配布されたベースラインのノートブックに手を加えたものを含む。モデルのライセンスと出典は Hugging Face の各モデルの README を参照。
