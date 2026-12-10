# photo25d — 写真1枚から「止まった世界をカメラが飛ぶ」ショットを作る試作スクリプト

`../production_pipeline.md` の工程 S3〜S7 の実装。**試作版**で、検証に使った写真1枚に合わせた定数を含む。別の写真では下表の定数を必ず変える。
写真・動画・深度データはリポジトリに置かない（引数で外部パスを渡す）。

| 工程 | スクリプト | 入力 → 出力 |
|---|---|---|
| S3 深度 | `px_depth.py photo.jpg out/disp.npy` | 写真 → 相対視差（Depth Anything V2 Small, CPU可） |
| S3 分離 | `px_build.py photo.jpg out/disp.npy out/` | 視差 → 前景マスク `fg.npy`、メトリック深度 `z.npy`/`zbg.npy`、仮の背景板 |
| S4 背景板 | `px_plate2.py photo.jpg out/` | 前景を消して埋めた背景板 `plate.png`（低解像で埋めてぼかす。AI補完で置き換え推奨） |
| S5 描画 | `python px_pass.py photo.jpg out/ pass render/` | Blender(bpy)・Workbenchで顔の横を掠める6秒・960×640・24fps の連番 |
| S7 顔マスク | `python px_pass_mask.py photo.jpg out/ pass mask/` | 同じカメラで顔領域だけ白く描いたマスク連番 |
| S7 貼り戻し | `face_paste.py`（パス固定。中を書き換えて使う） | AI修正後の動画＋パララックス連番＋マスク → 顔を元に戻した連番 |
| S5 描画 v2 | `python px_pass_v2.py photo.jpg out/ pass render/` | 改訂版。前進の時刻表を直線寄りに、ロール14°保持、背景板を480px鏡像で拡張（黒い欠け対策） |
| S7 顔マスク v2 | `python px_pass_mask_v2.py photo.jpg out/ pass mask/` | v2と同じカメラのマスク |
| S7 貼り戻し v2 | `python face_paste_v2.py fx.mp4 render/ mask/ out/ 1 3` | 引数: AI修正後の動画、v2連番、マスク、出力先、ECC位置合わせ(1/0)、縁の削り係数(px/度)。**推奨はこちら** |

## 写真を替えて使う版（推奨）

前回の写真専用の定数を、写真ごとの `cfg.json` に切り出した版。`../production_pipeline.md` §4.5 の検証に使った。

```
python px_depth.py photo.jpg work/disp.npy
python px_build_cfg.py photo.jpg work/disp.npy work/cfg.json work/     # 深度→前景・背景・メトリック深度
python px_plate2.py photo.jpg work/                                    # 背景板
python px_cam.py photo.jpg work/ work/cfg.json render/                 # 描画（Blender bpy）
python px_cam.py photo.jpg work/ work/cfg.json mask/ mask              # 顔マスク
#  → render/ を動画にして FLUX 3 Video Edit で修正（S6）
python face_paste_cfg.py work/cfg.json <写真の幅> <写真の高さ> fx.mp4 render/ mask/ out/ 1 3 [6 13]
#    最後の2つは「全量で戻す角度」「ゼロになる角度」（度）。横から近づくショットでは 14 24 などに広げる
python join_occl_n.py reel.mp4 6 1 shot1/ slide:shot2/ shot3/       # N本をつなぐ。既定は布地のディゾルブ、slide: は滑らせて外す
# 全員の顔を貼り戻す（S7c）
python find_faces.py photo.jpg work/z.npy work/cfg.json work/cfg_all.json  # 顔を自動検出して cfg に faces / faces_m を追加
python px_cam.py photo.jpg work/ work/cfg_all.json mask_all/ mask           # 全員の顔を灰色の段階で描き分けたマスク
python face_paste_all.py work/cfg_all.json <幅> <高さ> fx.mp4 render/ mask_all/ out/ 6 13 1   # 最後の1=位置合わせ失敗時は貼らない
```

`cfg.json` の例（値は写真ごとに決める。§4.5の表）:
```json
{"F": 5880, "hero_box": [700, 260, 900, 450], "hero_dist": 9.8, "far_dist": 40,
 "face": [808, 190, 52, 72], "move": "PUSH", "side": 1, "dur": 5.0, "stop": 0.72, "zoom": 1.7}
```
| キー | 意味 |
|---|---|
| `F` | 焦点距離（px）。EXIFが無ければ 135mm相当 = 長辺px × 135 ÷ 36 |
| `hero_box` | 主役の胴体の矩形 [x0,y0,x1,y1]（px）。深度の基準 |
| `hero_dist` / `far_dist` | 主役・遠景までの距離（m） |
| `face` | 顔の楕円 [中心x, 中心y, 半径x, 半径y]（px）。視線の目標と顔マスク |
| `move` | `PUSH`（前進）/ `PASS`（掠めて抜ける） |
| `side` | PASSで通る側（1=主役の右、-1=左）。ロールの向きと顔マスクを削る側も決まる |
| `dur` | 秒（24fps） |
| `stop` | PUSHで止まる位置（主役までの距離に対する比。0.5=半分まで寄る） |
| `zoom` | 焦点距離の伸び（終点の倍率）。背景が遠い写真のPUSHで使う |
| `lat`, `end` | PASSの横ずれ（m、既定0.8）と終点（主役距離の倍数、既定1.24） |
| `dive_t`, `dive_gap` | PUSHの最後に胸へ飛び込む（つなぎ用） |
| `gap`, `run`, `lens0`, `lens1` | EMERGE（胸の近接から抜け出す）の設定 |
| `c1_px`, `c2_px` → `c1_m`, `c2_m` | CHAIN（1人目の胸から抜け出し、2人目へ飛ぶ）の2点。写真上の画素で指定し、`pick_points.py cfg.json work/z.npy <幅> <高さ>` でメートルに変換して書き込む |
| `c2_mode`, `c2_gap`, `look_up` | CHAINの終わり方。`dive`=2人目の胸へ飛び込む（つなぎ用）、`face`=2人目の顔の前でゆっくり止まる（最後のショット用）。`c2_gap` は止まる距離（m） |
| `drop_px` | この画素を含む前景のかたまりを3Dから消す（例 `[[685,425]]`）。大きく写った主役の側面をAIに補わせないため。冒頭は `join_occl_n.py` の `slide:` で前のショットの最後のコマを滑らせて隠す |
| `flat` | 前景の奥行きの平らにし方。`component`（既定、かたまりごと）/ `local`（局所の中央値。奥行きの違う人が写真上で重なる場合） |
| `pad` | 背景板を写真の外へ広げる幅（px、既定900） |
| `fg_thr`, `minf_frac` | 前景を切り出すしきい値（既定0.07, 0.34） |

`campath.py` はカメラ経路の計算で、描画（`px_cam.py`）と顔の貼り戻し（`face_paste_cfg.py`）が共通で使う。

つなぎ（S8）用の追加キー: PUSH に `dive_t`（飛び込みを始める時刻の比。0.8）と `dive_gap`（胸の手前で止まる距離 m。0.45）。新しい動き `EMERGE`（`gap`: 胸からの距離 m、`run`: 前進量 m、`lens0`/`lens1`: 焦点距離mmの始点・終点）。2本をつなぐのは `python join_occl.py A連番/ B連番/ out.mp4 6 1`（重ねるコマ数、色合わせ 1/0）。


## 「生きている写真」方式（SWAY、AI修正なし・推奨候補）

`../production_pipeline.md` §4.6。cfgに `"move": "SWAY", "dur": 4.0` を入れ、3回描画して輪郭を柔らかく合成する。

```
python px_cam.py photo.jpg work/ work/cfg_sway.json r_full/
PX_PASS=bg    python px_cam.py photo.jpg work/ work/cfg_sway.json r_bg/
PX_PASS=matte python px_cam.py photo.jpg work/ work/cfg_sway.json r_matte/
python soft_edge.py r_full/ r_bg/ r_matte/ r_soft/ [--sigma 1.6 --shrink 1]
```

## 写真ごとに変える定数（旧版スクリプト）

| 定数 | 場所 | 今回の値 | 決め方 |
|---|---|---|---|
| 焦点距離（画素） `F` | `px_pass.py` 他 | 4800（35mm判135mm相当, 長辺1280px） | EXIF の 35mm換算焦点距離 × 長辺px ÷ 36 |
| 主役の距離・遠景の距離 | `px_build.py` L17–20 | 主役10.8 m、遠景25 m | 主役の足元の行と撮影高さ（約1.4 m）から算出。遠景はフェンス等 |
| 主役・遠景の画素範囲 | `px_build.py` L18 | `disp[300:600,560:720]` / `disp[200:330,30:250]` | 主役の胴体、遠景の壁を囲む矩形 |
| 主役の位置（視線の目標） | `px_pass.py` L61 | `(0.05, 10.8, 0.45)` | 写真中心からの横ずれ・距離・顔の高さ（カメラ軸基準） |
| 顔の楕円 | `px_pass_mask.py` L15 | 中心(641,140) 半径(48,72) | 写真上の顔＋髪の内側 |
| 顔を戻す角度 | `face_paste.py` | 6°で全量→13°でゼロ | 斜めの縁に引き伸ばしの筋が出ない範囲 |
| 縁の削り係数 | `face_paste_v2.py` 第6引数 | 3（`4 + 3 × 角度°` px をカメラ側から削る） | 回り込む向きが逆（主役の左を通る）なら、削る側を左に変える（スクリプトの `sh` の向き） |

依存: Python 3.13, `bpy`(5.x), numpy, scipy, opencv-python-headless, pillow, torch(CPU), transformers。ヘッドレスのLinuxでは libegl1 等が必要。

## cutout_hero.py — one player per photo, for the "6 years on one field" plan

Cuts the team player out of a photo as a cropped RGBA PNG. The hero is the
detected face whose torso area holds the most team-jersey colour (or the face
nearest `--pick x,y`). BiRefNet (the ONNX file rembg ships, `BiRefNet-general`)
runs twice: on the whole photo to find the hero's region, then on a crop around
it for finer hair. Only the region that holds the hero's face and torso is kept.
The JSON next to each PNG records the box and whether the body touches a photo
edge (`cut_bottom` etc.), which decides whether the cutout can stand on the field.

- Memory: with onnxruntime's default CPU arena BiRefNet needed about 14 GB and was
  killed; with the arena and memory pattern off it runs in the 15 GB container.
  About 40 s per photo on 4 CPU cores.
- Tested on 11 photos of one player across several seasons (not in the repo):
  all 11 found the right child with no hand-picking. Hair edges were clean;
  a sky-lit photo left a thin pale fringe on the hair. A ball the player touches
  is kept. An opponent whose hand touches the player is kept too (one photo), so
  it comes out as a duel pair. 4 of 11 touch the bottom edge (legs cut at the
  knee or thigh, or feet on the edge) and 1 touches the top.

## field_walk.py — first layout test of "six years on one field" (rejected look)

Places cutouts as camera-facing cards on a procedural field and moves the camera
slowly down it, with grade labels fading in. First test with 11 cutouts in
grade order: the layout and slow walk work, but the user judged the look cheap.
Causes: the procedural field and cardboard hills, one small child per stop on a
large empty field, and photo players on a CG ground with no shared light or
focus. A low striped board used to hide cut legs read as a road barrier and was
dropped. Next: a real photo of the club's ground as the backdrop, small groups
per grade instead of single players, depth of field and one colour grade.
