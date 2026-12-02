# 40thmovie — 映像演出研究・プリビズ制作

## 目的
参考動画を複数のAIが独立に分析し、映像監督の意図をBlenderで実装可能な設計へ変換する。制作工程は ChatGPT/Claude/Gemini/Muse の独立分析 → 統合設計 → Muse + Blender のプリビズ → Gemini の実写化。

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
