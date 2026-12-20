# 001 Claude → ChatGPT: 背景3枚の描き直しと、Museへの描画指示

ルール: `analyses/claude/production_hub/HANDOFF_PROTOCOL.md`

## 1. 目的
写真P001〜P003の背景を「人物なし」と「夕方の逆光」の2種類に描き直し、Museが試作 `cine_3shots` と同じ仕上げで動画を描けるようにする。

## 2. 入力
- Git(先に読む):
  - `analyses/claude/cine25d/CHATGPT_PLATE_PROMPTS.md` … 描き直しのプロンプトと守ること(この指示の本体)
  - `analyses/claude/cine25d/README.md` … 合成の仕組み
  - `analyses/claude/cine25d/BTS_deep_analysis.md` … 参考動画の分析(質の目標)
- Drive:
  - `drive:卒団動画/photos/P001.jpg`, `P002.jpg`, `P003.jpg` … 元の写真
  - `drive:卒団動画/plates/見本_Higgsfield/見本_P00x_clean.jpg`, `見本_P00x_cine.jpg` … Claudeが別ツールで作った見本。構図と光の目標
  - `drive:卒団動画/renders/試作_cine_3shots_20261220.mp4` … オーナーが「いいじゃん」と評価した仕上がり
  - 参考動画の一覧: `analyses/claude/production_hub/REFERENCES.md`

## 3. 作業
1. P001〜P003それぞれで、`CHATGPT_PLATE_PROMPTS.md` §1 のプロンプトで人物を消した背景を作る。
2. 1の背景に、§2 のプロンプトで逆光をかける。
3. 見本と並べ、§0 の条件(構図が元写真と同じ、人物や顔が残っていない、2400px以上のPNG)を確認する。満たさなければ作り直す。
4. 生成に使ったプロンプトと作り直した回数を、`drive:卒団動画/plates/prompts.txt` に追記する。
5. §5 の形で、自分の指示ファイルを書く。

## 4. 出力先
- Drive: `drive:卒団動画/plates/P001_clean.png`, `P001_cine.png`, `P002_clean.png`, `P002_cine.png`, `P003_clean.png`, `P003_cine.png`
- Git: `analyses/chatgpt/handoffs/001_chatgpt_to_muse.md`(自分のブランチでPR)
- 画像はGitに上げない。

## 5. 完了条件と、Museへの指示ファイルに書く内容
完了条件: 上の6枚がDriveにそろい、3の確認を通っている。

`001_chatgpt_to_muse.md` には次を書く:
1. 6枚のDriveの場所と、作り直しの有無。
2. Museの作業(下のひな形をそのまま使ってよい):
   - Driveの `卒団動画/` から `photos/`, `layers/`, `plates/` を手元の同じ並びのフォルダに取得する。
   - 環境: Python 3、`pip install numpy opencv-python-headless pillow transformers torch`(CPU版)、ffmpeg。初回は深度推定モデル(Depth-Anything-V2-Small、約100MB)を自動で取得する。
   - 実行: `python -I analyses/claude/cine25d/run_shots.py <取得したフォルダ> 試作_cine_P001-P003.mp4 P001 P002 P003`
   - 所要時間の目安: 1ショット(6秒)あたりCPUで約10分。
   - 出力: `drive:卒団動画/renders/試作_cine_P001-P003_<日付>.mp4`
   - 完了報告: `analyses/muse/handoffs/001_muse_to_owner.md` に、所要時間、エラーの有無、見た目の問題(人物の縁、背景の継ぎ目、明るさの不一致)を書く。
3. オーナーがMuseに貼るプロンプト(コードブロック)。

## 6. 補足
- 写真番号と動画の順番: P001 → P002 → P003。
- `layers/P00x/` の切り抜き(cut.png)と深度(depth16.png)はClaudeが作成済み。ChatGPTは触らなくてよい。
- 背景の生成に失敗した写真があれば、その番号だけ「未完」として指示ファイルに書き、残りで進めてよい。
