# Gemini 担当：プリビズ映像演出設計・Blender自動生成パッケージ

## 1. 概要
本ディレクトリは、リポジトリ `s1-1985/40thmovie` の `gemini` 担当ブランチ／フォルダ提出用成果物です。
他AIの分析結果は参照せず、提供された3本の参考動画（縦型9:16、超広角ワンカット風カオスアクション・バレットタイム演出）の映像解析のみに基づいて独立に設計しています。
※Publicリポジトリの規約に従い、参考動画本体・実在人物写真・個人情報は一切含んでいません。

## 2. ディレクトリ構成
```text
gemini/
├── README_gemini.md                 # 本ドキュメント（概要・実行手順・PR手順）
├── 01_analysis_and_storyboard.md    # 3動画の深層演出分析・空間配置図・詳細絵コンテ・速度変化設計
├── 02_camera_and_keyframes.md       # 3Dカメラ軌道図・レンズ画角・速度ランプ（F-Curve）キーフレーム仕様
└── scripts/
    └── previs_generator.py          # Muse Linux / Blender 4.x用 プリビズ自動生成スクリプト
```

## 3. Muse Linux 環境での Blender 実行手順
MuseのLinux環境上で、以下のコマンドにより各プリセットの `.blend` ファイルおよび連番プレビューを自動生成できます。

### シーンファイル（.blend）のみ高速生成する場合
```bash
blender --background --python gemini/scripts/previs_generator.py -- --preset video_1_underwater_office --fps 30 --output ./out_previs
blender --background --python gemini/scripts/previs_generator.py -- --preset video_2_spark_hall --fps 30 --output ./out_previs
blender --background --python gemini/scripts/previs_generator.py -- --preset video_3_retro_parlor --fps 30 --output ./out_previs
```

### 連番PNGプレビューまで一括レンダリングする場合
```bash
blender --background --python gemini/scripts/previs_generator.py -- --preset video_1_underwater_office --fps 30 --render --output ./out_previs
```

## 4. プリセット対応表
- `video_1_underwater_office`（`1000296062.mp4` 準拠 / 約56秒・1680f）：水中オフィス空間・CRTモニタ・回転椅子・浮遊書類・泡・回遊エイ/魚プロキシ・高速カメラすり抜け＆バレットタイム。
- `video_2_spark_hall`（`1000296061.mp4` 準拠 / 約48秒・1434f）：大会議場/議場風ホール・演台マイク・放射状スパーク火花・飛散書類・カウンター沿い高速トラック＆閃光フリーズ。
- `video_3_retro_parlor`（`1000296060.mp4` 準拠 / 約74秒・2213f）：レトロ応接室/ラウンジ・ベロア椅子・フリンジランプ・ガラスランプシェード＆ティーカップ・液滴/タバコ/眼鏡の超近接スローすり抜け。
