# Muse 分析 — 40thmovie

担当: Muse（ブランチ `analysis/muse`、本フォルダ `analyses/muse/` のみ）。
他AIの成果物は参照していない（独立分析）。

## 対象動画

オーナー提供の縦型参考動画3本（720×1280、30fps）。いずれも同一作家の
一連の作品で、内容は「凍結した群衆の中をカメラだけが飛ぶ」演出のバリエーション:

- A（56.1s）: 水中のオフィス
- B（48.0s）: 議場風ホールと火花
- C（73.9s）: バー/レストラン

公開リポジトリのため、動画本体・抜粋画像・実写真・個人情報は含めない。
分析は演出構造に限り、被写体の人物を特定する記述はしない。

## 分析方法

- ffprobe で仕様を実測し、全編を2秒間隔、重要区間を0.5秒間隔でフレーム抽出して観察。
- フレーム間差分量を毎秒集計し、カメラ運動の持続とエンドカード位置を裏付け。
- ffmpeg の scene 検出で高変化点を取り、遮蔽位置との一致を確認。
- 観察事実と制作仮説を分離し、数値は推定と明記（詳細は analysis.md）。

## 成果物

| ファイル | 内容 |
|---|---|
| `analysis.md` | 参考動画3本の時系列分析、共通文法、定量推定、驚きの仕組み、仮説、未確認点 |
| `muse_instructions.md` | Muse にそのまま渡せる実装指示書（環境・手順・禁止事項・分担） |
| `storyboard.md` | 10秒プリビズの絵コンテ（ビート表、つなぎ図、構図の約束事） |
| `camera_keyframes.csv` | カメラキー22点（time_s,frame,x,y,z,target,roll,lens,subject,beat）。previs.py の KEYS から生成した正本 |
| `camera_path_top.svg` | カメラ軌道の上面図（模式図） |
| `height_profile.svg` | 高さとロールの時間変化図（模式図） |
| `quality_checks.md` | 合格条件、検証結果、修正した欠陥、未検証事項 |
| `previs.py` | Blender 4.2 用 Python。Workbench / headless で実行検証済み |

## previs.py の実行（検証済み）

前提: Blender 4.2.9 headless。Workbench には Mesa EGL のローカル構成が必要
（LD_LIBRARY_PATH / __EGL_VENDOR_LIBRARY_DIRS / LIBGL_ALWAYS_SOFTWARE=1）。

```bash
blender --background --python previs.py -- --stills    # 静止画14点＋近接診断（実測 約18秒）
blender --background --python previs.py -- --preview   # 384x216 プレビュー（実測 約27秒）
blender --background --python previs.py                # 640x360 本出力
blender --background --python previs.py -- --export-csv camera_keyframes.csv
```

## 制約

- レンダラーは Workbench のみ。Cycles 禁止。影・反射・AO なし（速度優先、
  最終品質は生成AI側が担う）。
- プリビズの人物は関節プロキシであり、顔の同一性は扱わない
  （同一性は生成AI側の条件で、崩れた場合の代替案を quality_checks.md に記載）。
- 本フォルダ以外（main、他AIのフォルダ）には書き込まない。PR のマージはオーナーが行う。
