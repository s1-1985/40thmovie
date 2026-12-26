# ツール
必要なもの: numpy, scipy, opencv-python, librosa, pycolmap, moderngl, libEGL(Mesa), ffmpeg。

## 参考動画を測る
動画は `REFDIR/名前.mp4`（A, B, C など）に置く。結果は `REFWORK` に出る。動画やコマ画像はGitに入れない。
```bash
export REFDIR=/path/ref REFWORK=/path/work; mkdir -p $REFWORK/sfm
python joins.py A $REFDIR/A.mp4                 # カットの候補
python decode.py A 360 640; python rush.py A A 144 256   # 画面の流れと、近い物の割合
python sound_sync.py A B C                      # 音との一致（rush.py の後）
python sfm.py A A1 0 412 6                      # カメラ経路の復元（動画 名札 始めのコマ 終わり 間隔）
python camera_path.py; python light_by_distance.py       # A1〜A6を復元した後。顔の枠は参考A専用
python rigid.py A 360x640 6 15 0:412            # 世界が止まっているか
```
`sfm.py` の画面サイズと、作者の透かしを避ける枠は、720×1280の参考A/B/Cに合わせてある。

## 写真なしで photo_dive を試す
```bash
mkdir -p WORK; cp -r ../../photo_dive WORK/code
python standin.py WORK                          # 人形と芝を作る
bash ton_all.sh WORK                            # 次の写真を置く時刻
python dive_speed.py WORK/code/scenes.py        # カメラの速さ
python cover.py WORK                            # 近い物が画面を覆う割合
python face_scale.py WORK                       # 顔の拡大率
bash render_quick.sh WORK 4 0.4 test            # 確認用の動画（4並列）
```
