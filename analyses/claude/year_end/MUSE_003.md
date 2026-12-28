# Museへの依頼: 似た写真を間引いて詰め直す(作り直し・工程2)

手元の `thumbs_*.zip` と `manifest.csv`(工程1の出力)を使う。元写真のダウンロードや再変換は不要。

1. 同じ場所の `dedupe_thumbs.py` を実行する(Python3, Pillow, numpy)。

       python3 dedupe_thumbs.py <ZIPのあるフォルダ> <manifest.csv> <空の出力フォルダ>

2. 出力の `rep_*.zip` と `groups.csv` を、Drive「年末動画」/`_work2` の下の新しいフォルダ `rep` に上げる。各ZIPは10MB未満。
3. `manifest.csv` も `rep` にコピーする。
4. 「入力・残した・ZIP」の行を報告する。あわせて、残した枚数が月ごとに何枚かも書く。

写真、CSV、ZIPはGitや公開の場に上げない。共有リンクを作らない。元の写真と `thumbs_*.zip` は消さない。
