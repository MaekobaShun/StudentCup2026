# SIGNATE × TECH OCEAN Student Cup 2026

学生限定のデータ分析コンペティション用リポジトリ。

## 課題概要

架空の企業データセットを用い、各企業が「従業員向けDX教育商材」を購入するか（購入=1／非購入=0）を予測する二値分類モデルを構築する。

- **評価指標**: F1 Score（binary）
- **データ**: 企業基本情報 / 財務三表 / アンケート（数値・カテゴリ・自然言語の異種混合）

## スケジュール

| 日程 | 内容 |
|---|---|
| 2026.08.03 12:00 | コンペ開始 |
| 2026.08.21 23:59 | チーム結成締切 |
| 2026.09.03 23:59 | コンペ終了 |
| 2026.09.16 18:00 | ファイナル（表彰式・プレゼン審査） |

## ディレクトリ構成（予定）

```
.
├── description.csv      # カラム説明
├── train.csv            # 学習データ
├── test.csv             # テストデータ
├── sample_submit.csv    # 提出フォーマット
├── notebooks/           # 探索・実験用ノートブック
├── src/                 # 特徴量・学習・推論コード
└── submissions/         # 提出ファイル
```

## セットアップ

```bash
# 仮想環境（任意）
python -m venv .venv
source .venv/bin/activate   # macOS / Linux
# .venv\Scripts\activate    # Windows

pip install -r requirements.txt
```

## ベースライン

```bash
python src/baseline.py            # ロジスティック回帰
# -> submissions/baseline_logistic.csv

python src/baseline_lightgbm.py   # LightGBM
# -> submissions/baseline_lightgbm.csv
```
