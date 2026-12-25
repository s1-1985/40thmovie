# cine25d: 写真1枚から作る2.5Dのシネマ風カット

作成: Claude(2026-12-20)。BTS系の参考動画(`BTS_deep_analysis.md`)の方向で作った試作のスクリプトだ。オーナーの評価は、前の版(proto25d)が「低クオリティすぎる」、この版(cine_3shots、17秒・写真3枚)が「いいじゃん」。

## 仕組み
1. 主役を切り抜く: `../photo25d/cutout_hero.py`(BiRefNet)
2. 写真の深度を推定する: `../photo25d/px_depth.py`(Depth Anything V2 Small)
3. 背景をAIで描き直す。主役と、地面から浮き出た物(ボール、他の子)を消した背景 `inp/NAME.png` と、それを逆光にした `inp/NAME_cine.png` を作る。作り方は `CHATGPT_PLATE_PROMPTS.md` を参照。
4. `cine25d.py` で合成する。
   - 逆光にした背景を、それ自身の深度で4層に分ける。主役より手前の層は、主役の足元より下だけに置く。
   - 主役と浮き出た物は、元の写真の画素のまま使う。色味を背景に寄せ、太陽側の縁取りと足元の影を加える。
   - 舞う粒子を、奥・中・手前の3層に置く。
   - カメラは低い位置からの回り込みで、最後に顔へ寄る。`SIDE=±1` で回り込む向きを変える。最後の12%で加速して突っ込む(次のカットへのつなぎ)。
   - ピントは主役の距離を追う。各層は、ピントからの距離に応じてぼかす。動きぶれは、1コマを3回描いて平均する。
   - 仕上げに、逆光のにじみ、フィルム風の階調、影のティール、周辺の減光、粒子感、上下の黒帯を加える。
   - 描画は射影変換による合成で、3Dレンダラーは使わない(`../layer_orbit/homography_render.py` と同じ考え方)。

## 使い方
```
# WD に src/NAME.jpg, cut/NAME.png+json, dep_NAME.npy, inp/NAME.png, inp/NAME_cine.png, dep_NAME_cine.npy を置く
SIDE=1 python cine25d.py WD out.mp4 NAME      # 6秒・24fps・1280x720
ffmpeg -i a.mp4 -i b.mp4 -filter_complex "[0][1]xfade=transition=fade:duration=0.4:offset=5.6" out.mp4
```
処理時間はこの環境で1カット(6秒)あたり約9分(CPUのみ)。

## 既知の弱点
- 主役は昼の順光で撮られた写真なので、逆光の背景と光の向きが完全には合わない。
- 顔が小さい写真に寄ると、肌が荒れる。寄りは、元の画素の約1.5倍までにとどめる。
- 足が切れた写真は、地面に立って見えない。
- 参考動画にある「手前を横切る物」「エフェクトの層」「写真の中の写真の枠」は、まだ入れていない(`BTS_deep_analysis.md` §3)。

`proto25d.py` は前の版(背景をぼかしで埋めた版)で、`cine25d.py` が中で関数を読み込むため残してある。

## Muse用ランナー(run_shots.py)
Driveの `卒団動画/` と同じ並び(`photos/`, `layers/P00x/`, `plates/`)のフォルダから、ショットを順に描いて0.4秒のフェードでつなぐ。
```
python -I run_shots.py <卒団動画フォルダ> out.mp4 P001 P002 P003
```
- 背景(`plates/P00x_clean.png`, `P00x_cine.png`)はChatGPTが作る。切り抜きと深度(`layers/`)はClaudeが作成済み。
- 逆光背景の深度は、無ければ初回に自動で推定する。
- 確認用に `STEP=30` を付けるとコマを間引いて描く(このときの動画は1コマになるので、`cine_wd/frc_*/` の画像で確認する)。
