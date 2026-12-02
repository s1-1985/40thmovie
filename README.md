# 40thmovie — 映像演出研究・プリビズ制作

## 目的
参考動画を複数のAIが独立に分析し、映像監督の意図をBlenderで実装可能な設計へ変換する。制作工程は ChatGPT/Claude/Gemini/Muse の独立分析 → ラフ絵コンテ → 技術・統合設計 → Muse + Blender の軽量プリビズ → 絵コンテとの比較検証 → Gemini の実写化。

## 共通条件
- 10秒、横16:9、ワンカット風。人物は超スロー、カメラは大胆な三次元移動。
- 被写体の前後密度、遮蔽と解放、極端な接近、高低差、ロール、緩急を重視。背面を映すこと自体を目的にしない。
- 本人の顔立ち・体格・衣服を維持することが最優先。生成AIによる完全な同一性維持は保証されない。
- BlenderはMuseのheadless環境、Workbenchを基本としCyclesは禁止。低解像度で先に検証。
- 現在Publicのため、実写真、参考動画本体、人物を特定できる情報、認証情報は登録禁止。素材は許諾のある環境で別途提供。Private化後も権利・同意を確認する。

## 作業ルール
各AIは指定のブランチと自分のフォルダだけに書き込む。分析完了まで他AIの成果物を読まない。mainへの直接書き込み、他AIのブランチ変更、PRの自己マージは禁止。独立した成果はPRで提出し、オーナーの承認後に統合する。

| AI | branch | folder |
|---|---|---|
| ChatGPT | analysis/chatgpt | analyses/chatgpt/ |
| Claude | analysis/claude | analyses/claude/ |
| Gemini | analysis/gemini | analyses/gemini/ |
| Muse | analysis/muse | analyses/muse/ |

共通の依頼仕様は [ANALYSIS_TASK.md](ANALYSIS_TASK.md)。統合設計は別ブランチ integration/previs-v5 で実施する予定。

## 制作標準（2026-12-02）
今後は [絵コンテ先行方式](docs/STORYBOARD_FIRST.md) を必須とする。[V5-R3の12コマ記録](docs/V5_R3_ROUGH_STORYBOARD.md) と [模式図](docs/storyboard_template.svg) を共通フォーマットの参考とする。絵コンテは演出、実写真は本人性、承認プリビズはカメラワークの正本。実装前に絵コンテを確認し、軽量レンダーと目標構図を比較する。
