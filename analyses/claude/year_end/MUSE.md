# Muse への指示: 年末動画の間引きと候補一覧(工程1)

## 目的
`drive:年末動画/` の全素材を機械的に間引き、ChatGPT が選定できる一覧画像と表を作る。色補正、顔ぼかし、動画化はまだしない。

## 入力
- `drive:年末動画/` 直下の写真・動画と `_index.csv`。`_contact`、`_json` は対象外。
- `年末動画用` で始まる別フォルダは使わない(ボツ版)。
- `drive:年末動画/` 直下で `file_` で始まる png は写真ではないので対象から外す。
- 同じフォルダの `shortlist.py`。

- `IMG_` で始まるファイルはすべて5月のフェス(`shortlist.py` が同じ行事にまとめる)。

## 作業
1. 素材を VM の作業フォルダにコピーする(`_index.csv` も)。
2. `pip install pillow numpy`(HEIC があれば `pillow-heif`)。動画があるので ffmpeg を用意する。
3. `python3 shortlist.py <コピー先> <出力先> --target 600`
4. `report.json` を確認する。`unreadable` と `not_in_index` が 0 でなければ、理由を報告する。
5. 出力の `manifest.csv`、`events.csv`、`report.json`、`sheets/`、`test/` を `drive:年末動画/_work/` に置く。`thumbs/` は置かない。

## 完了条件
- `files` が素材の数と一致する(対象外にした数も書く)。
- `sheets/photo_001.jpg` を開き、番号が写真と重ならず読めることを確かめる。
- `similar to` と記録した組を無作為に10組見て、別の場面がまとめられていないか確かめる。2組以上違えば、止めて報告する。
- `events.csv` の行事名を目で見て、同じ行事が表記ゆれで分かれていないか報告する。

## 禁止
元ファイルの変更・削除・移動。共有リンクの作成。写真、ファイル名、行事名、表を GitHub に置くこと。

## 報告
`report.json` の内容と上の確認結果を、オーナーに返す。GitHub に書く場合は件数だけにする。
