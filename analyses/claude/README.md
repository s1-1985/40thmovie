# analyses/claude — Claude 担当の分析とプリビズ設計

担当AI: Claude / branch: `analysis/claude`。他AIの成果物は参照していない。

## 対象動画
ユーザー提示の参考動画3本（縦9:16・720×1280・30fps・48〜74秒）。バー乱闘（A）、議場乱闘（B）、水没オフィス（C）。動画本体・抜粋画像・人物の写真は置いていない。
重要: 課題の想定（10秒・16:9・試合写真）と異なるため、題材ではなく**カメラ文法**を抽出し、10秒16:9の選手プリビズへ写像した（analysis.md §0, §7）。

## 成果物
| ファイル | 内容 |
|---|---|
| `analysis.md` | 3本の時系列分析、カメラ推定、共通技法G1〜G10、驚きの理由、限界 |
| `muse_instructions.md` | Museへの実装指示書（手順、ビート表、素材規約、顔が崩れる場合の代替案） |
| `storyboard.md` | 空間配置図・カメラ軌道図（上面/側面）・速度/ロール曲線・絵コンテ10枚 |
| `camera_keyframes.csv` | カメラ正本（0.125s刻み、81行） |
| `quality_checks.md` | 合格条件・実測結果・未検証事項 |
| `previs.py` | Blender用スクリプト（**bpy 5.3 headlessで動作確認済み**） |
| `diagrams/*.svg` | 配置図・軌道図・時間曲線（自動生成） |
| `preview/` | プロキシ（実写でない）のWorkbenchプレビュー mp4・キーフレーム絵コンテ・0.5秒刻みシート |
| `reference_metrics_1s.csv` | 参考動画の1秒ごとの計測値（動画の数値のみ） |
| `tools/` | `build_path.py`（設計表→CSV）, `check_path.py`（幾何検証）, `make_diagrams.py`, `make_storyboard_sheet.py`, `analyze_reference.py`, `check_report.txt` |

## 再現手順
```bash
python3 -I tools/build_path.py      # 設計表→camera_keyframes.csv
python3 -I tools/check_path.py --table
python3 -I tools/make_diagrams.py
blender -b -P previs.py -- --video --out /tmp/previs_ --res 640x360
```

## 分析方法と制約
- ffmpegで全編1fps、重要区間0.5秒刻みに展開して目視。10fps縮小画像で位相相関・フレーム差を計測。数値(m/°/mm)は見かけからの推測。
- 参考動画は生成AI映像の可能性が高く、空間が物理的に一貫しない。音声は未分析。
- 軌道は参考動画の「意図」を再現する設計であり、参考動画の軌道の複製ではない。
- 実写素材なし。人物はプロキシ。顔の完全な同一性は保証されない（muse_instructions.md §8）。
