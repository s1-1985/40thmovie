# 40thmovie — Ver.5 統合仕様（制作指示完成版）
状態: 設計確定案・Muse実装待ち。統合プリビズはまだレンダリングしていない。

## 目的
人間では決して入り込めない、一瞬のプレーの中に観客自身が飛び込んでいく映像。10秒、横16:9、24fps、240枚、ワンカット風。実写真の黄色黒の選手が主役。人物の本人性は演出より上位。Muse＋Blenderでプリビズ→Geminiで実写化する既定方式は維持する。

## 読む順序
1. [統合分析](integrated_analysis.md): 4案比較・矛盾・採否
2. [絵コンテ](master_storyboard.md): 10秒の画面設計
3. [Muse実装指示](master_instructions.md): 実装契約・数値・成果物
4. [検証仕様](acceptance.md): 合格判定と再試行
5. [Gemini指示](gemini_prompt.md): 承認されたプリビズと写真を実写化
6. [基準軌道図](baseline_camera.svg): Muse既存CSVに基づく出発点（新軌道の検証結果ではない）

## 正本とブランチ
独立案は main の analyses/claude, analyses/chatgpt, analyses/muse, gemini に保存済み（PR #1〜4）。
実装の基盤は analyses/muse/previs.py。コピーして integration/previs-v5/work/ に作業し、原本を変更しない。Museにはこのフォルダの指示を渡す。main直接書き込みや他AIフォルダの変更は禁止。別途実装ブランチにPRを出す。
実写真・参考動画本体・切り抜きは公開Gitに置かない。必要な素材はオーナーから許諾済み経路で提供。現時点では写真A〜Eの既存の呼称を使うが、写真の内容とポーズが一致するかは実装着手時に照合する。円陣終止を基本とするが、これは統合者の演出判断でありオーナー指定ではない。顔終止の代替案も記載する。