# 求人レコメンドシステム 研究・実験基盤

求人レコメンドの実験ができる再利用可能なPython基盤です。

## アーキテクチャ

```
[User Request]
      │
      ▼
┌─────────────────────────────┐
│  Stage 1: 候補生成          │
│  - CrossJoin (全組み合わせ)  │
│  - Two-Tower (埋め込み+ANN) │
└─────────────┬───────────────┘
              │ Top-K候補
              ▼
┌─────────────────────────────┐
│  Stage 2: ランキング        │
│  - GBDT (LightGBM)          │
└─────────────┬───────────────┘
              │
              ▼
┌─────────────────────────────┐
│  Stage 3: 後処理            │
│  - 多様性フィルタ           │
│  - ビジネスルール           │
└─────────────┬───────────────┘
              ▼
      [Final Top-N]
```

## セットアップ

```bash
# uv のインストール（未インストールの場合）
curl -LsSf https://astral.sh/uv/install.sh | sh

# プロジェクトのセットアップ
uv sync

# 開発用依存関係も含める場合
uv sync --extra dev

# LightGBMが動作しない場合（macOS）
brew install libomp
```

## クイックスタート

### 1. 単一実験の実行

```bash
uv run python scripts/run_experiment.py --config configs/experiments/crossjoin_gbdt.yaml
```

### 2. 複数実験の比較

```bash
uv run python scripts/run_experiment.py --compare \
  configs/experiments/crossjoin_gbdt.yaml \
  configs/experiments/twotower_gbdt.yaml
```

### 3. データ生成のみ

```bash
uv run python scripts/run_experiment.py --generate-data --n-users 1000 --n-jobs 500
```

### 4. Kaggleデータセットを使用

```bash
# Kaggle CLIのインストール
uv add kaggle

# APIキーの設定（~/.kaggle/kaggle.json）
# https://www.kaggle.com/settings から "Create New Token" でダウンロード

# データのダウンロード
kaggle competitions download -c job-recommendation -p data/raw/job-recommendation
unzip data/raw/job-recommendation/*.zip -d data/raw/job-recommendation

# 実験実行
uv run python scripts/run_experiment.py --config configs/experiments/kaggle_job_recommendation.yaml
```

## プロジェクト構造

```
├── configs/                    # 実験設定ファイル
│   └── experiments/
│       ├── crossjoin_gbdt.yaml
│       ├── twotower_gbdt.yaml
│       └── baseline_popularity.yaml
│
├── src/
│   ├── data/                   # データ関連
│   │   ├── models.py           # User, Job, Interaction
│   │   ├── generator.py        # ダミーデータ生成
│   │   ├── features.py         # 特徴量エンジニアリング
│   │   └── splitter.py         # データ分割
│   │
│   ├── retrieval/              # Stage 1: 候補生成
│   │   ├── cross_join.py
│   │   └── two_tower.py
│   │
│   ├── ranking/                # Stage 2: ランキング
│   │   └── gbdt_ranker.py
│   │
│   ├── postprocess/            # Stage 3: 後処理
│   │   ├── diversity.py
│   │   └── rules.py
│   │
│   ├── pipeline/               # パイプライン統合
│   │   └── recommender.py
│   │
│   ├── evaluation/             # 評価指標
│   │   ├── metrics.py
│   │   └── evaluator.py
│   │
│   └── experiment/             # 実験管理
│       ├── runner.py
│       └── tracker.py
│
├── scripts/
│   └── run_experiment.py       # メインスクリプト
│
├── tests/                      # テストコード
└── outputs/                    # 実験結果
```

## 設定ファイル例

```yaml
experiment:
  name: crossjoin_gbdt
  seed: 42

data:
  n_users: 1000
  n_jobs: 500
  n_interactions: 10000
  split:
    train: 0.7
    val: 0.15
    test: 0.15

retrieval:
  method: cross_join  # or two_tower
  k: 100

ranking:
  method: gbdt
  params:
    num_leaves: 31
    learning_rate: 0.1
    n_estimators: 100

postprocess:
  - method: diversity
    params:
      max_per_category: 3

evaluation:
  metrics: [precision, recall, ndcg, map]
  k_values: [5, 10, 20]
```

## 拡張方法

### 新しいRetrieverの追加

```python
from src.retrieval.base import BaseRetriever
from src.retrieval.registry import RetrieverRegistry

@RetrieverRegistry.register("my_retriever")
class MyRetriever(BaseRetriever):
    @property
    def name(self) -> str:
        return "my_retriever"

    def fit(self, dataset):
        # 学習処理
        return self

    def retrieve(self, user_id, k=100, exclude_seen=True):
        # 候補生成処理
        return job_ids
```

### 新しいRankerの追加

```python
from src.ranking.base import BaseRanker
from src.ranking.registry import RankerRegistry

@RankerRegistry.register("my_ranker")
class MyRanker(BaseRanker):
    @property
    def name(self) -> str:
        return "my_ranker"

    def fit(self, features, labels, val_features=None, val_labels=None):
        # 学習処理
        return self

    def predict(self, features):
        # スコア予測
        return scores
```

## 評価指標

- Precision@K
- Recall@K
- NDCG@K
- MAP@K
- Hit Rate@K
- MRR@K
- Coverage

## テスト

```bash
uv run pytest tests/ -v
```

## ライセンス

MIT
