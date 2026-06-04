# Lightroom風軽量NR調査メモ

2026-06-04 作成。目的は、Adobe Lightroom / Camera Raw のノイズ除去そのものを
再現することではなく、`radiance_codec` の near-lossless / visually-lossless 圧縮に
転用できる古典的な軽量NR構造を抽出すること。

## 結論

- Lightroomの現行 `Denoise` はAI系で、Adobe公式ブログではRawのデモザイクとノイズ除去を
  1ステップで行うMLモデルとして説明されている。これは軽量NR改造の直接対象ではない。
- ただし、Lightroom / Camera Rawの旧来手動NRと、AdobeのEric Chan氏による公開特許には、
  軽量NRとして使える骨格がかなり具体的に出ている。
- `radiance_codec` に効きそうな核は次の4点。
  - linear RGBのまま処理せず、ノイズの信号依存性をならす `flat noise space` に近い空間へ移す。
  - RGBを輝度 + 色差へ分離する。
  - 色差は強めに、ただし輝度/色差のエッジを見ながら平滑化する。
  - 輝度はdetail/non-detailを分け、平坦部だけを強めに、エッジやテクスチャは方向性を保って弱く処理する。
- このプロジェクトでは、NR済み画像をそのまま完成品にするより、
  `signal` / `residual` / `mask` を作るための分離器として使うのが安全。

## ソースの位置づけ

### 1. 現行AI Denoise

Adobe公式ブログでは、2023年のLightroom / Camera Raw `Denoise` はAI機能として説明されている。
Eric Chan氏の記事によると、モデルはRaw mosaic patternの補間とノイズ除去を同時に行うように
訓練され、学習には高ノイズ/低ノイズの画像patchペア、大規模なノイズシミュレーション、
shadow pattern noiseを学ぶためのdark frame集合が使われている。

重要な示唆:

- Raw段階の情報を使えるなら、デモザイク後よりもノイズ分離しやすい。
- shadowのpattern noiseは、通常画像だけでなくdark frame的な統計を持つと強い。
- ただしこの機能は深層学習・GPU寄りで、軽量codec部品としてそのまま入れる対象ではない。

Adobe公式ヘルプでは、Denoise対象はBayer/X-Trans mosaic raw、Linear DNG、HDR/Pano DNG、
Apple ProRAWなどとされ、JPEG/TIFF/HEIC/JXL/AVIF/PSD等は対象外とされている。
EXRを直接Lightroom Denoiseへ渡す設計は期待しない方がよい。

Sources:

- Adobe Blog, `Denoise demystified`:
  https://blog.adobe.com/en/publish/2023/04/18/denoise-demystified
- Adobe Help, `Easily enhance image quality in Lightroom`:
  https://helpx.adobe.com/lightroom-cc/using/enhance-details.html

### 2. 手動NRスライダー

Lightroom Classic公式ヘルプでは、ノイズを大きく
`luminance` と `chroma/color` に分けて扱う。

- `Luminance`: 輝度ノイズを減らす。
- `Luminance Detail`: 高いほどdetailを残すがノイズも残りやすい。低いほど滑らかだがdetailを消しやすい。
- `Luminance Contrast`: 高いほどcontrastを保つがmottlingを出しやすい。低いほど滑らかだがcontrastを落としやすい。
- `Color`: 色ノイズを減らす。
- `Color Detail`: 高いほど細い色エッジを守るが色speckleが残りやすい。低いほど色speckleを消すが色にじみが出やすい。

またLightroom 5.2系の資料では `Color Smoothness` が追加され、
shadowなどに出る低周波の色むら/色blotchを抑える用途として説明されている。
これは現在の我々の `full YCoCgが黄色い` / `暗部色差が暴れる` 問題に近い。

Sources:

- Adobe Help, `How to retouch photos in Lightroom Classic`:
  https://helpx.adobe.com/id_en/lightroom-classic/help/retouch-photos.html
- Lightroom 5.2 update PDF:
  https://ptgmedia.pearsoncmg.com/imprint_downloads/peachpit/peachpit/bookreg/9780321934406/lr5-2-update.pdf

### 3. Adobe特許 US7983511B1

Google Patents上の `Methods and apparatus for noise reduction in digital images` は、
Eric Chan氏が発明者、Adobeが譲受人として登録されている。これはLightroom現行実装そのものの
公開ではないが、Camera Raw / Lightroom系の古典NR思想を読むには非常に有用。

注意:

- 特許文書なので、ここに書かれた方法がLightroomの現在の手動NRそのものとは限らない。
- 実装時は、特許・ライセンスの扱いを別途確認すること。ここでは研究メモとして扱う。

Source:

- Google Patents, `US7983511B1`:
  https://patents.google.com/patent/US7983511

## 特許から読める古典NRパイプライン

### 1. Linear space to flat noise space

特許では、デジタルカメラのノイズ標準偏差を次のようにモデル化している。

```text
N(z) = sqrt(A * z + B)
```

- `A`: photon / shot noise に相当する係数。
- `B`: 光がない状態でも出るcamera system/read noiseに相当する係数。
- `z`: 0-1正規化された平均輝度/信号値。

この式は、明るさによってノイズ量が変わることを意味する。そこで特許では、
フィルタ前にlinear値を `flat noise space` へ変換し、ノイズ量が信号値に依存しにくい状態へ
持っていく。

実装上は、厳密なカメラ校正がなくても次の近似が候補になる。

- `log2(x + eps)`
- `asinh(x / scale)`
- `gamma075`
- Anscombe風の `sqrt(A*x+B)` 型変換

現在の `radiance_codec` では `signed-log`, `gamma075`, `asinh` をすでに試しており、
Lightroom風NRでもこの空間選択が最初の探索軸になる。

### 2. RGB to YCC

flat noise space化した後、RGBをYCCのような輝度 + 2色差へ変換する。
特許では、輝度と色の空間周波数感度が違うため、別々の方法を使えることが利点として説明されている。

`radiance_codec` では、既にYCoCg系があるため、最初は独自YCCではなく `YCoCg` でよい。
ただし、full画像でglobal chroma rangeが広がり黄色化した問題があるので、
次の点は必須。

- global chroma rangeをそのまま信用しない。
- low-frequency chromaとhigh-frequency chromaを分ける。
- chroma外れ値はrangeを広げるのではなく、escapeまたは別routeへ逃がす。

### 3. Color / chroma noise reduction

特許の高品質color NRは、色差チャンネルを2D近傍でweighted averageする。
重みは色差だけでなく、輝度Yと両方の色差C1/C2を見て決める。

この意味:

- 色差だけを見ると、輝度エッジをまたいで色がにじむ。
- Y, C1, C2全部の差を見れば、明るさエッジ・色エッジの両方で平滑化を止めやすい。
- 半径はノイズが少なければ小さく、高ノイズや低周波色むらには大きくできる。

特許のfast color NRはさらにcodec向き。

1. 2-level pyramidを作る。
2. high-pass chromaにrank filterをかけ、色speckleをclipする。
3. high-pass chromaへsoft thresholdをかけ、小さい高周波色差を消し、大きい色エッジを残す。
4. low-pass chromaへ重めのedge-aware smoothingをかける。
5. low-pass + high-passを戻す。

これは現在の圧縮方針とかなり噛み合う。

- low-pass chroma: 低解像度で精度高めに保存。
- high-pass chroma: 多くを捨てる/粗量子化/統計再合成。
- 強い色エッジ: escapeやC7/C8 routeで保持。

### 4. Luminance noise reduction

輝度Yは人間が敏感なので、色差より慎重に扱う。
特許ではdetail pixelとnon-detail pixelを分ける。

- detail pixel:
  - エッジやテクスチャ候補。
  - local window内の差が閾値を超えるかで判定する。
  - filterは1D。方向はlocal gradientに垂直、つまりエッジに沿う方向。
  - エッジをまたがず、エッジに沿ってノイズをならす。
- non-detail pixel:
  - 平坦/滑らか領域。
  - 2D filterで強めに平滑化する。

fast luminance NRではpyramidを使う。

- low-passだけに2D filterをかける。
- high-pass各階層のdetailには1D edge-aligned filterをかける。
- 小さいkernelでも低解像度階層では広い範囲に効く。

`radiance_codec` の暗部階調問題では、Yを強くNRしてしまうとbandingやグラデーション消失が出る。
したがって最初は `luma NR` を完成画像へ強く適用せず、
危険maskやresidual分類を作るために使う方がよい。

## radiance_codecへの落とし込み

### 使い方A: 完成画像をNRする

これは圧縮率は伸びやすいが、画質リスクが高い。

```text
original RGB
  -> flat/log space
  -> YCoCg
  -> Lightroom風NR
  -> quantize signal
  -> decode時はNR後signalを再構成
```

リスク:

- 暗部階調が少し消えるだけでユーザー目視に引っかかる。
- ハイライトdetailが落ちるとすぐ分かる。
- NRの見た目が良くても、オリジナルと違う絵になる。

この使い方は、`machine-not-obviously-different` の最終段階まで温存する。

### 使い方B: NRを分離器/mask生成器にする

現時点の本命はこちら。

```text
original RGB
  -> flat/log space
  -> YCoCg
  -> Lightroom風NRで signal estimate を作る
  -> residual = original - signal
  -> residualの性質で領域分類
      - Yの滑らかな階調: 保存/高bit route
      - Yの高周波detail: edge/detail route
      - chroma低周波: low-res map
      - chroma高周波speckle: 捨てる/粗量子化/共分散再合成
```

利点:

- NR出力そのものを信じすぎない。
- 「何を捨ててよいか」の判定に使える。
- 既存の `Y9C7`, `Y9C6/C7 router`, clipped range, dark bits route と組み合わせやすい。

### 使い方C: ChromaだけLightroom風にする

一番安全で、最初に試す価値が高い。

```text
flat/log RGB
  -> YCoCg
  -> Yは既存routeを維持
  -> Co/Cgだけ
      - low-pass chroma: guided/bilateral smoothing + 低解像度保存
      - high-pass chroma: rank clip + soft threshold + sparse escape
  -> RGBへ戻す
```

期待:

- full画像で出た黄色化/色味ズレを減らせる可能性。
- 暗部色差ノイズをかなり削れる。
- 輝度階調には手を出さないため、暗部bandingリスクが比較的小さい。

危険:

- 色差を削りすぎると、黒寄り/脱色/境界違和感が出る。
- low-frequency chromaを粗くしすぎると、full画像の明るい部分で一目で色が変わる。

## 軽量実装案

### Phase 1: Chroma-only Lightroom-style probe

新規スクリプト候補:

```text
scripts/probe_lightroom_chroma_nr.py
```

2026-06-04 実装時点では、特許名に寄せず、
`scripts/probe_vst_chroma_nr.py` として追加した。中身は
一般的なvariance-stabilized transform + YCoCg chroma-only low/high分離。

処理:

1. `sample_DSCF0009.EXR` をcrop512/crop1024/fullで読む。
2. `flat_transform` を選ぶ。
   - `gamma075`
   - `signed-log`
   - `asinh`
   - `sqrt_noise(A,B)` 近似
3. YCoCgへ変換。
4. Co/Cgを2-level pyramidへ分解。
5. high-pass Co/Cg:
   - 3x3 rank clip。
   - soft threshold:

```text
h_keep = h * (1 - exp(-(abs(h) / kT)^2))
```

6. low-pass Co/Cg:
   - guided filterまたはbilateral近似。
   - guideはY、またはY/Co/Cgのjoint guide。
7. Yは原則そのまま。
8. RGBへ戻し、previewと代理審査員で評価。
9. payload見積もり:
   - low-pass chroma entropy
   - high-pass sparse escape rate
   - thresholded residual entropy

最初のパラメータ:

```text
flat_transform: gamma075, signed-log
pyramid_scale: 2, 4
lowpass_radius: 4, 8, 16
lowpass_eps: 0.01, 0.05, 0.1
rank_r: 1, 2
kT: 0.5, 1.0, 1.5 * local_noise_sigma
chroma_bits_low: 6, 7, 8
chroma_escape_bits: 8, 10
```

判定:

- full通常表示で黄色化しない。
- crop暗部をユーザー側+3段表示して階調が飛ばない。
- highlight detailが落ちない。
- 推定サイズが `Y9C7 full 24.8MB` より下がる。

### Phase 2: Luma weak NR / risk mask

Chroma-onlyで色問題が改善した後に行う。

新規スクリプト候補:

```text
scripts/probe_lightroom_luma_mask.py
```

処理:

1. flat/log Yを作る。
2. local gradient / local variance / detail thresholdで分類。
3. non-detail dark smoothだけ弱くguided smoothingする。
4. `original Y - smoothed Y` を見て、階調を支えるresidualを検出。
5. そのresidualが必要な場所だけbits10/escape routeに送る。

重要:

- Yを直接消すのではなく、`どこを守るか` のmaskとして使う。
- 今までの `dark-smooth` maskを置き換える、または強化する役割。

### Phase 3: Combined codec route

候補:

```text
Y route:
  base Y9 or signed-log/gamma075 bits9
  risk mask only Y10/escape

Co/Cg route:
  low-pass chroma 低解像度 C7/C8
  high-pass chroma thresholded sparse escape
  dark chroma high-passは原則捨てる/共分散再合成
```

この構造なら、Lightroom風の品質思想を入れつつ、既存codecのindex entropy問題にも対処できる。

## これまでの失敗との接続

### log RGB guided covariance probe

`scripts/probe_dark_guided_covariance.py` では、log RGBを直接guided filterでsignal/noise分離した。

結果:

- 共分散ノイズmapは非常に安い。
- しかしサイズの大半はsignal indexが支配した。
- RGB直接処理なので、輝度階調・色差ノイズ・デモザイク由来構造が混ざった。

Lightroom風に直すなら:

- RGB直接ではなくYCoCg/YCCへ分ける。
- Yは守る。
- Co/Cgを強く処理する。
- residual分類はYとCo/Cgで別々に行う。

### YCoCg full黄色化

full画像で `Y9C7` やclipped range候補が黄色寄りになった。
原因候補は、global chroma rangeの広がりと、低周波chromaの扱いが粗いこと。

Lightroom風に直すなら:

- chromaをlow/high frequencyへ分ける。
- low-frequency chromaは小さくても丁寧に保持する。
- high-frequency chromaは人間に見えにくいので大胆に削る。
- 強い色エッジだけescapeする。

### 暗部banding

bits8/9やdark maskで暗部階調が飛んだ。
これはYの微細residualを雑に捨てていることが主因。

Lightroom風に直すなら:

- Yの平滑領域を強く圧縮する前に、local gradient continuityを見る。
- 暗部の滑らかな階調に必要なY residualだけを保存する。
- 色差ノイズ削減でサイズを稼ぎ、その分Y救済へbitを回す。

## 実装時の注意

- Lightroomそのものの再実装を目指さない。
  - 公開情報から一般化した `flat space + luma/chroma分離 + edge-aware filter` として実装する。
- 特許文書の式や手順をそのまま固定実装するのではなく、codec向けに変形する。
  - guided filter、box mean、rank clip、soft threshold、pyramid程度の一般的部品で構成する。
- 代理審査員を必ず使う。
  - 通常表示
  - 暗部持ち上げ相当
  - highlight detail
  - hue/chroma bias
- 目視サンプルは少なくする。
  - ユーザー確認は最大2-3枚。
  - full画像確認を早めに入れる。cropだけで決めない。

## 次にやるなら

1. `probe_lightroom_chroma_nr.py` を作る。
2. `sample_DSCF0009` crop512で、chroma-only NRの見た目とpayloadを測る。
3. crop1024で暗部階調を確認する。
4. fullで黄色化が戻るか確認する。
5. 効いた場合だけ、Y risk maskへ進む。

最初の成功条件:

- Yにほぼ手を入れず、fullの色味が `Y9C7 full` よりオリジナルに近い。
- 暗部+3段相当で階調が悪化しない。
- 推定サイズが `24.8MB` より下がる見込みがある。

この順番なら、Lightroom的な「人間が嫌うノイズだけ掃除する」知見を使いつつ、
今回のcodec目標である画質優先の20-25MB探索に自然につながる。

## 2026-06-04 初回probe結果

スクリプト:

```text
scripts/probe_vst_chroma_nr.py
```

設計:

- RGBへ一般的なVSTをかける。
  - `gamma075`
  - `sqrtvst`
  - `linear` control
- VST後RGBをYCoCgへ変換。
- YはNRしない。Y planeを量子化して保持する。
- Co/Cgだけ、Yをguideにしたguided low-passへ通す。
- `chroma = low + high` と分け、highはsoft thresholdしてsparse escapeする。

DSCF crop512 結果:

- 高品質control:
  - `vstchroma_gamma075_Y9_CL8_H8_s1_r2_ge0.1_tm0`
  - `PASS/PASS`
  - 推定 `423,994 bytes`, `7.42x`
  - high保持率 `100%`
  - payload内訳:
    - Y `65,054 bytes`
    - chroma low `69,434 bytes`
    - chroma high `289,242 bytes`
    - high mask `8 bytes`
  - dark detail delta `-0.89%`
  - lift dark detail delta `-1.10%`
  - highlight detail delta `+2.66%`
- 攻め候補:
  - `vstchroma_gamma075_Y10_CL8_H8_s2_r2_ge0.1_tm1`
  - `PASS/REJECT`
  - 推定 `265,216 bytes`, `11.86x`
  - high保持率 `50.98%`
  - payload内訳:
    - Y `90,859 bytes`
    - chroma low `27,419 bytes`
    - chroma high `117,289 bytes`
    - high mask `29,393 bytes`
  - dark detail delta `-2.89%`
  - lift dark detail delta `-2.63%`
  - highlight detail delta `+1.98%`

PNG:

- `outputs/previews/vst_chroma_nr/sample_DSCF0009_crop512_original_w4_g2.2.png`
- `outputs/previews/vst_chroma_nr/sample_DSCF0009_crop512_vstchroma_gamma075_Y9_CL8_H8_s1_r2_ge0_1_tm0_w4_g2.2_decoded.png`
- `outputs/previews/vst_chroma_nr/sample_DSCF0009_crop512_vstchroma_gamma075_Y10_CL8_H8_s2_r2_ge0_1_tm1_w4_g2.2_decoded.png`

判断:

- VST + chroma-only分離は、通常表示では破綻しにくい。
- しかし20-25MB級の主routeとしては、このままでは弱い。
  - 高品質controlは `7.42x` で重い。
  - highを約半分に削ると `11.86x` まで伸びるが、暗部lift評価でREJECT。
- サイズ支配はchroma high。
  - 高品質controlでは high payloadが約 `289KB` で最大。
  - highを削るとサイズは下がるが、暗部/質感に影響する。
- したがって次の使い道は「完成画像をNRする」ではなく、
  `Co/Cg highのどこが本当に必要か` を測るmask/selector作り。
- full確認はまだしていない。cropだけで決めない。
