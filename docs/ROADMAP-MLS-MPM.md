# 2D GPU MLS-MPM ロードマップ

更新日: 2026-10-24

状態: Gate 0 のGPU操作ラボ、Gate 2の基本操作、Gate 4の水・油接触／小石接触／破断prototypeを実装済み。S3/S4の小規模な制御GPU fixtureは通過したが、scene-scale物理受け入れ、Android/iOS実機、材料校正、Gate 5の製品統合は未完了。既存のβ v0.2は維持する。

2026-10-13にApple Metal 3 / Headless Chrome 154で14,696粒子sceneを計測し、別途小規模S3/S4 fixtureと45粒子・5材料の回帰を確認した。これらは同日に記録したsource hashと旧scene構成に対する歴史的結果である。2026-10-14に初期sceneを3,674粒子へ変更したため、旧benchmarkは新しいsceneの性能・物理受け入れを示さない。adaptive CFL/recoveryは現行sourceに実装済みだが、新scene scaleでの物理・性能受け入れは未実施である。詳細は[引継ぎ・動作確認手順](./HANDOFF-MLS-MPM-2026-10-13.md)を参照する。

## 材料表現の調査・詳細計画

LiquidFun を参考にした圧力・体積応答、自由表面、材料間接触、変形・弾性復元の知見と
調査根拠は [４論点の調査資料](./RESEARCH-MLS-MPM-MATERIALS.md) に記録する。
現在のGPU pass・buffer・時間制御を出発点にする
[材料表現のGPU実装ロードマップ](./ROADMAP-MLS-MPM-MATERIALS.md) は、
Gate 4接触prototypeの部分実装と、残る実装・検証の詳細計画であり、Gateの合格記録とは区別する。

操作可能な2D物理空間の段階計画は、実装と受け入れ検証を扱う
[ステージ1–4](./ROADMAP-MLS-MPM-STAGES-1-4.md) と、
気体・気泡・熱・相変化の設計と導入条件を扱う
[ステージ5–6](./ROADMAP-MLS-MPM-STAGES-5-6.md) に分ける。
1–4のコードが存在することと物理ゲート合格は区別し、5–6はゲートを通るまで実装しない。

### LiquidFun の混合材料ボール・spring vineを持ち込む範囲（2026-10-24）

対象は [LiquidFun比較workload](./LIQUIDFUN-BENCHMARK.md) の水・油・ink・soil、
弾性ボール、spring vine。workloadは流体各800粒子（計3,200）、弾性ボール10群×12粒子、
spring vine 10本×48粒子で、配置・seed・比較条件はMLS-MPM用fixtureへ移しやすい。
LiquidFunのparticle systemは計3,800粒子で、別に24個のfracture node bodyを持つ。
ただし同じ粒子配置や見た目を作れても、物理モデルや係数が等価とは限らない。

| 要素 | 持ち込みやすさ | MLS-MPM側で必要な対応 |
|---|---|---|
| 粒子配置・群・seed・比較条件 | 高い | 幾何と再現条件を移す。単位・質量・参照体積は各solverの契約に沿って設定し、粒子数だけで性能を同等とみなさない。 |
| 弾性ボール | 中程度 | まず単相Neo-Hookean粒子群として形状回復を試す。LiquidFunのelastic flagとは別モデルなので、粒子間隔・面積／質量・格子幅・λ/μを校正する。 |
| 細いspring vine | 低い | 現行のbondは破断・damage用、辺長制約は三頂点三角形専用で、一般の弾性ばね鎖ではない。破断bondの意味を流用せず、独立したrest length・剛性・減衰・時間積分を設計するか、太さのある連続体ストリップとして近似する。 |
| water/oil/ink/soilの混在 | 部分的 | 水・油とpowderの材料モデルはあるが、LiquidFunの粒子flagやstrengthと直接対応しない。追加相には格子場、材料則、相間接触の設計と検証が必要。 |
| 流体と弾性ボールの接触 | 要拡張 | 現行の液体–固体接触は三角形小石を対象とする。変形する塊の表面proxyまたは一般化したcontact fieldを別途評価する。 |

**進め方**: まず同じ配置を独立fixtureへ移し、単一弾性ボールの落下・衝突・形状回復を校正する。次にvineを「太い連続体」と「独立した弾性bond鎖」のどちらで表すか選び、単独試験で伸縮・減衰・エネルギー挙動を確認する。最後に水／油との接触を追加し、貫入・運動量・数値安定性・GPU時間を測る。Tait/PB-MPM等の液体試作は時間刻みや液体圧力の候補であり、spring vineの構造モデルを代替しない。

この評価は移植候補の仕分けであり、既存Gate/Mの合格やMLS-MPMラボへの機能追加を意味しない。

2026-10-14のscene retuneでは、水2,000・油1,500・小石50個・破断solid24粒子の合計を
3,674粒子（旧14,696の1/4）にした。固体粒子の参照面積は25から100へ4倍、固体質量は1から4へ4倍。
液体間隔は9から18へ2倍にし、初回retuneでは液体総質量を維持するため参照面積を25から100へ4倍にした。
さらに今回、液体粒子の参照面積を100から400へ4倍とし、密度0.02・0.016を保った。
総参照面積は水800,000・油600,000（合計1.4M world-area units）、
総質量は水16,000・油9,600で、各相とも直前設定から4倍にした。
初期速度、小石描画、EOS係数（160,000・120,000）、相境界の接触biasも更新済み。
粒子数、初期座標、間隔は変えていない。新しいGPU benchmarkとscene-scale物理受け入れが必要である。

現行solverのチューニングは [パフォーマンス計測・検討指針](./PERFORMANCE-MLS-MPM.md) と
[パフォーマンスチューニングのロードマップ](./ROADMAP-MLS-MPM-PERFORMANCE.md) に分離する。
P1–P5の性能改善では計測とロードマップを先に完成させ、物理条件を変えないソース変更をその後まとめて行う。
これは性能最適化の順序で、物理時間積分を扱うM2には適用しない。M2のCFL microstep/recoveryは
現行作業treeの未commit変更であり、scene-scale物理受け入れに先立って検証する。

現在の進捗、再現可能な動作確認手順、検証上の知見をまとめた
[MLS-MPM作業引継ぎ・動作確認手順](./HANDOFF-MLS-MPM-2026-10-13.md)を追加した。
この記録の測定結果は制御fixtureと旧sceneの範囲に限り、未完了の物理gateを合格扱いにしない。

### ロードマップの読み方

- **Gate 0–5** ([本書](./ROADMAP-MLS-MPM.md)): 操作PoCから製品統合までの全体ゲート。
- **S1–S4** ([Stage 1–4](./ROADMAP-MLS-MPM-STAGES-1-4.md)): 傾き、emitter/outlet、水・油、破断の機能別受け入れ。
- **Stage 5–6** ([Stage 5–6](./ROADMAP-MLS-MPM-STAGES-5-6.md)): 気体・熱・相変化の後続物理領域。
- **M0–M7** ([材料ロードマップ](./ROADMAP-MLS-MPM-MATERIALS.md)): solver/material physics の詳細gate。
- **P0–P5** ([性能ロードマップ](./ROADMAP-MLS-MPM-PERFORMANCE.md)): 性能計測と最適化候補。

番号は同じ時系列を表さない。特に、本書の **Gate 5（モバイル・製品統合）** と
後続物理の **Stage 5（気体・キャビテーション）**、材料ロードマップの **M5/M7** は別のgateである。
Gate 4のprototypeやM4の一部実装が存在することも、各物理gateの合格を意味しない。

### 現在の推奨作業順（2026-10-14）

1. **M2のCFL time steppingをscene retune後に再検証する**。adaptive microstep/recoveryは実装済みだが、
   既存の変更前M0 snapshotと細かいstepのreferenceを使ったunit/type check・実GPU確認を新sceneで行う。
   rollback後も要求時間を全て処理すること、retry上限・512
   microstep/frame予算で明示的に停止すること、細かいstepのreferenceへ収束することを確認する。
   結果が揃うまでM2合格や後続sceneの物理受け入れを宣言しない。
2. **M0 baselineとM3 geometryを現行sourceで取り直す**。seed・材料・grid・dtを固定し、
   面積fieldの物理的意味と診断指標を明確にする。表示用occupancyをcontact pressureの証拠に使わない。
3. **S3.1のscene-scale水・油normal contactを受け入れる**。層状／斜めinterface、速度・密度差を
   増やし、crossing、penetration、gap、相別mass/momentumの測定条件と許容値を先に決める。
   表面張力はこのgateに混ぜず、必要性を確認した後に別判定する。
4. **S4 loaded fractureを単体、次に流体連成で確認する**。6×4 bodyのdamage pattern、
   fragment motion、mass/momentum、boundsを測り、解像度依存のfailure thresholdを校正する。
5. **S1/S2の端末・操作確認を完了し、S1–S4統合gateを行う**。sensor許可・向き、emitter停止、
   material別追加、capacity境界、outlet対象、fluid loadからfractureまでを記録する。
6. **Gate 5の対象端末baselineを測る**。30 FPS・持続時間・熱・memoryを評価し、必要な場合だけ
   物理baselineを固定した後でP5等の性能変更を行う。変更後もS3/S4のoracleを再実行する。
7. **Stage 5–6 runtimeは上記gateとbuffer予算を通過してから**設計を選ぶ。
   先行できるのは調査・モデル比較であり、gas/thermal stateを現行solverへ追加することではない。

32×はstretch goalのままにし、scene-scale物理の許容条件が定まる前に、係数・dt・解像度を変えて
性能目標へ合わせない。S1/S2の低コストなmanual smoke checkは他の作業中に先行してもよいが、
統合gateの完了条件は省略しない。

現行ラボの初期sceneは水2,000・油1,500・正三角形の Neo-Hookean 弾性小石50個
（各3粒子、計150粒子）に、6×4 nodeの破断solid24粒子を加えた3,674 active粒子である。
小石は8列×7行（最終行2個）に中心間隔150 world unitsで配置し、
各三角形の辺長・水平幅は枠幅の6%（132 world units）、`objectId`を3〜52とした。
水・油の初速は各成分±64、小石頂点は±240、破断solidは各成分±80 world units/sの
独立擬似乱数で与える。小石頂点の速度差から初期角運動量が生じる。
水・油の基準密度は0.02・0.016。初回retuneでは粒子参照面積25→100・個数1/4・間隔9→18により
各相の総参照面積と質量を維持した。MPM専用sceneでは液体参照面積を100→1,600へ16倍にし、
総参照面積は水3.2M・油2.4M（合計5.6M world-area units）、総質量は水64,000・油38,400である。
液体の粒子数・間隔18・相対初期座標は同じで、
全初期物体をY方向に4,500移動して底部余白を保つ。液体密度とEOS係数は変更しない。
MPM gridは220×600 cell（cellSize 10、world 2,200×6,000）とし、LiquidFun比較sceneのgridは維持する。
現行GPU容量は1,000,000の固定予約。grid拡張分を含む全bufferは約243.63 MBと推定する。
2026-10-13までの14,696粒子sceneの時間・メモリ・物理結果は歴史的baselineであり、
現構成の性能根拠にしない。初回局所CPU/GPU比較は位置・変形と速度に別々の誤差基準を使う。

**性能変更の実装結果**: 粒子別の応力・アフィン運動量precomputeと１batch１compute passを実装した。
８stepではcompute passが48から１、dispatchが48から56になる。100万capacityのGPU bufferは、
上記ブラウザー確認時の約201 MBからcache分16 MBを加えた約217 MBになった。
同一物理条件の暖機後A/B３組でGPU step medianは11.8〜16.1%短縮し、
５構成則・batch/単発・pick/drag/clone・容量・render・rollbackの小規模回帰を確認した。
これは材料間接触や自由表面の拡張、モバイル・長時間性能のGate合格ではない。

## 現在の実装状況

- **Gate 0**: `/labs/mpm` に GPU 粒子描画、要求時ピッキング、ドラッグ、複製を実装。粒子位置・速度は GPU buffer を正本とし、毎フレーム全量 readback はしない。ユーザーからラボが動作したとの報告あり。長時間・性能測定は未確認。
- **Gate 1**: `src/lib/mpm/reference/` にCPU reference、`src/lib/mpm/kernels/` にGPU上のP2G / grid update / G2PとGPU描画を実装。`/labs/mpm/kernels` で初回stepのCPU reference比較を行う。Neo-Hookeanの基準シーンを含む。2026-10-13にApple Metal 3 / Headless Chrome 154で旧14,696粒子sceneのGPU shader compile・dispatch・数値statusを確認し、別途45粒子・５モデル・８stepのCPU/GPU回帰も通過した。新sceneは3,674粒子・220×600 gridで初期macrostepが適応CFLにより2 retry・25 microstepsで完了した。他GPU/端末での実行、持続実行、scene-scale物理精度は未確認。
- **Gate 2**: `/labs/mpm/kernels` に Gate 0 の操作を統合する。選択時だけ16 byteのGPU結果を読み戻し、ドラッグはgrid上の減衰付き局所力、複製は連続した `objectId` 範囲をGPU内でコピーする。粒子と ID buffer は初期化時に固定容量を確保し、容量超過は明示的に拒否する。基本操作はユーザー確認済み。長時間操作、容量境界、readback、数値安定性、性能は未確認。
- **Gate 3**: 粒子単位でNeo-HookeanとSnow型2D弾塑性モデルを選べる。Snow型は主伸長の降伏射影と塑性体積履歴を持ち、両モデルを同一のGPU粒子配列に置ける。CPU referenceとlayoutテストは実装済み。専用の可視化シーンはGate 4ラボに置き換わった。45粒子・５モデル・８stepのGPU parityは確認したが、繰返し塑性負荷、`Jp`・変形の長期挙動、clone後の材料状態は未完了。
- **Gate 4 液体モデル**: 水・油には引張応力のない弱圧縮性EOS `p = λ min(det(F) - 1, 0)`（基準密度0.02・0.016、係数160,000・120,000）を使う。係数は40,000・30,000だった旧sceneから4倍。MPM専用sceneの液体参照面積は1,600（400からさらに4倍）、各相の総参照面積は水3.2M・油2.4M（合計5.6M world-area units）、総質量は水64,000・油38,400である。粒子数・相対初期座標・間隔18は変えず、各相の参照体積・質量を初回retuneから16倍にした。密度とEOS係数は据え置きで、液体の描画マーカー半径は従来の2倍。液体は体積を保つ極分解回転へ射影し、G2P後の `det(F)` は0.5〜2に制限する。EOSは圧縮時の復元力を調整するもので、参照体積や自由表面の膨張量を直接増やす係数ではない。粉体のDrucker-Prager風モデルと `det(F) >= 0.5` 安定化はsolverに残すが、初期シーンには使わない。
- **Gate 4 scene・contact**: 現シーンは水2,000・油1,500・Neo-Hookean弾性小石50個（各3粒子、計150粒子）に6×4 nodeの破断solid（24粒子）を加えた計3,674粒で、GPU capacityは1,000,000。固体の参照面積は100（旧25の4倍）、固体質量は4（旧1の4倍）。水・油は相別格子速度場で法線接触を行い、同一nodeの相体積バランス `2 min(Vw, Vo) / (Vw + Vo)` と接近速度に応じた分離biasを等量・反対向きimpulseで適用する。液体の相接触approach速度倍率は1で、相対運動を増幅しない。水・油は各総質量64,000・38,400で、旧400面積sceneの4倍。CPU fixtureでは低速・±64 world units/sの高速接近、複数dtで分離と運動量を確認したが、実機・scene-scaleの完全な界面分離や長時間の安定性は未検証である。
- **Gate 4 pebble・描画**: 小石は独立`objectId`の正三角形（辺長132、中心間隔150 world units、λ20・μ10）で、各頂点を±240 world units/s、水・油を各成分±64、破断solidを各成分±80から独立抽選する。小石は液体領域へ配置し、surface・particle-marker両modeで塗り三角形と輪郭線を描く。三辺に位置制約を適用し、液体–小石は三角形距離場と両側法線impulse、小石同士はSAT法線接触を使う。水・油の密度差による相対沈降・浮上も近似する。surface/particle markerは物理面積と分離した2倍の描画面積係数を使う。水・油のsurface colorは優勢相と狭い界面highlightで表示するが、色による物理的完全分離を保証しない。
- **Gate 4 検証・限界**: 旧220×150 gridでの固定capacity buffer予約は231,188,500 byte。220×600 gridではnode関連bufferが約12.44 MB増え、全体で約243.63 MBと推定する。0.217 ms median / 0.256 ms p95のprofileは液体参照面積100の旧設定であり、新設定へ適用しない。面積400・旧gridの通常固定dt benchmarkはparticle 509の変形更新上限に達した。これはadaptive CFL経路とは異なる。新設定では初回macrostepの適応CFL回復を確認したが、integrated browserがhidden状態のため持続実行・時間計測・画面上のscene確認は未完了。高速度CPU/GPU contact fixture（相対接近速度128 world units/s）は8 stepで分離、質量保存、運動量保存を確認した。短時間・単一端末の結果は描画込み性能やscene-scale物理品質を保証しない。CPU/GPU比較は各材料の局所サンプルとし、全量readbackを避ける。接線摩擦、表面張力、濡れ、完全な界面分離、連続衝突検出、scene-scale運動量・貫入誤差、長時間安定性は未実装または未検証であり、M4合格とはしない。
- **Gate 4 速度設定**: 描画目標15・30・60・90・120 FPS（既定60 FPS）と、0.5×〜32×の速度倍率（既定2×）を選べる。UIのmacrostepは1/240秒で、CFL条件に応じて内部microstepへ分割する。adaptive CFLは材料由来の波速・速度上限、GPU guard、違反microstepのrollbackと少なくとも倍刻みによる再試行を持つ。再試行回数に固定上限はなく、初回512・失敗分を含むbatch合計1,024 microstepの共有予算で制限する。予算内で進められない未処理時間は表示・保持する。左右揺れは初期停止し、ボタンで既定±240 world units/s²・0.16 Hzを開始／停止できる。時間会計・長時間安定性・新scene実機性能の検証は残っており、受け入れ済みとは扱わない。
- **未実装**: 接線摩擦、表面張力・濡れ・完全な非混和性／分離、連続衝突検出、粉体の塑性圧密・校正。
- **未確認**: Gate 1の弾性基準検証とGate 3のSnow型繰返し塑性負荷、Gate 2〜4の容量境界・操作readback、水・油・小石のscene-scale貫入／運動量／長時間復元、新しいGate 4条件での描画込み実効時間倍率、Android/iOS実機での長時間・熱・性能試験。ラボの性能表示はブラウザー側の測定値で、pass単位のGPU timestampではない。
- **統合方針**: 実験画面は `/labs/mpm` に隔離し、通常画面 `/` の β v0.2 と既存のクラッシュ対策を置き換えない。

## 1. 目的と前提

- WebGPU を使った 2D MLS-MPM の実現可能性を、小さな PoC から確認する。
- 水の自由表面に加え、ゼリー状・塑性の物体を遊びにできるかを評価する。
- GPU 状態の選択・ドラッグ・複製を早期に検証し、毎フレームの粒子状態読み戻しを避ける。
- Android Chrome と iOS Safari を対象とする。WebGPU が使えない端末では、既存エンジンを当面のフォールバックとして残す。
- 物理精度を最初から完成させず、操作性・安定性・持続性能で段階的に判断する。

MLS-MPM は候補エンジンであり、製品全体への採用は各ゲートを通過してから決める。既存エンジンと新エンジンは、検証完了まで同じ実装を置き換えない。

## 2. 最初に固定する設計境界

サブエージェントへ並行作業を依頼する前に、実装責任者が次の共有契約だけを定義する。

- 粒子データ: 位置、速度、アフィン速度行列、変形勾配、材料 ID、オブジェクト ID、生存状態。
- GPU シミュレーション状態は GPU が正本とし、CPU へ全粒子配列を毎フレーム返さない。
- 操作は小さなコマンドとして渡す。選択結果の ID など必要最小限の情報だけ、イベント時に非同期で読み戻す。
- 数値計算、GPU デバイス管理、操作、描画は別モジュールにする。UI ルートから WGSL や MLS-MPM の内部状態へ直接依存させない。
- PoC は `/labs/mpm` 相当の独立画面に置き、既存のトップ画面とシミュレーションを変更しない。
- GPU 非対応、デバイス喪失、初期化失敗は明示し、既存 β へ戻れるようにする。

共有インターフェース案:

```ts
interface MpmBackend {
  initialize(config: MpmConfig): Promise<void>;
  step(input: MpmStepInput): void;
  pick(point: WorldPoint): Promise<ParticleSelection | null>;
  beginDrag(selection: ParticleSelection, target: WorldPoint): void;
  updateDrag(target: WorldPoint): void;
  endDrag(): void;
  clone(selection: ParticleSelection, offset: WorldVector): Promise<boolean>;
  dispose(): void;
}
```

この契約では粒子配列を公開しない。`pick` や `clone` が内部で GPU 状態にアクセスし、CPU には小さな結果だけを返す。型・WGSL の buffer layout・`pick` / `clone` の失敗条件を並行作業開始前に固定する。

## 3. ロードマップと判定ゲート

### Gate 0 — 操作と GPU 状態の PoC

MLS-MPM の完全な実装より先に行う。合成粒子データを GPU buffer に置き、次を確認する。

1. 画面座標から選んだ粒子 ID を取得する。読み戻しはタップ時のみとし、非同期に行う。
2. ドラッグ入力を GPU コマンドとして送り、粒子状態を GPU 上で更新する。
3. 選択対象の複製を GPU 上で行い、容量上限・失敗を扱う。
4. 描画とシミュレーションを GPU 状態から続け、毎フレーム全粒子を CPU に転送しない。
5. 流体用の「局所的な力・追従」と、ゼリー等の「オブジェクトとしての移動」を分けられるか試す。

**合格条件**

- 1 分以上の連続操作で、粒子状態の全量 readback が発生しない。
- 選択、ドラッグ、複製が一連の操作として動作し、容量不足などの失敗を UI に返せる。
- 実機で 30 fps を目標に測定でき、WebGPU 非対応時は既存画面を壊さない。

ここで GPU 状態との操作が成立しない場合は、MLS-MPM の物理機能を増やす前に、選択単位や複製対象を見直す。

### Gate 1 — 2D MLS-MPM の数値コア

- まず単一材料、重力、閉じた境界の小さな 2D シーンを作る。
- MLS-MPM の P2G、格子更新、G2P を GPU compute pass に分ける。
- WGSL の P2G 集約方法を早期に決める。WGSL の標準 atomic は整数型であるため、固定小数点 atomics と gather 方式などを比較し、精度・オーバーフロー・性能を確認する。
- CPU の小規模 reference implementation と比較し、粒子数、境界、異常値をテストする。
- 水一種類で、傾き重力による移動、壁への衝突、停止・再開を確認する。

**実装済みの検証画面**: `/labs/mpm/kernels` で単一材料の Neo-Hookean 弾性モデルを実行し、
初回1ステップを CPU reference と照合する。
この画面を WebGPU 対応端末で開き、CPU/GPU 誤差、壁、停止・再開、数値状態を確認する。
画面が表示されるだけでは Gate 1 の合格とはせず、実機での数値結果を記録する。

**合格条件**

- 既知の初期条件で粒子が境界を抜けず、NaN / Infinity が発生しない。
- 粒子数・質量が意図せず増減しない。外力なしのテストで挙動を再現できる。
- GPU 計算と reference implementation の差を計測し、許容誤差を記録する。

### Gate 2 — 操作 PoC と MLS-MPM の統合

- Gate 0 の選択、ドラッグ、複製を MLS-MPM 粒子状態へ接続する。
- 流体は個々の粒子を固定するのではなく、選択点まわりの力または追従制約として扱う。
- ゼリー・塑性体は安定した `objectId` を使ったグループ選択を候補とする。
- 選択、ドラッグ、複製中の粒子上限、GPU buffer 再確保、操作キャンセルを確認する。

液体の連結粒子を毎タップで CPU flood-fill する設計は採らない。液体の選択意味（一点、ブラシ半径、塊）と、物体の選択意味（object ID）を分けて評価する。

**実装状況**: 単一材料の弾性クラスターを対象に、GPU上の最近傍選択、grid上の局所力ドラッグ、
`objectId` グループのGPU複製を実装する。複製時のbuffer再確保は行わず、初期化時の固定容量と
明示的な上限通知を使う。ポインターキャンセル、ページ非表示、GPU device loss でドラッグを
終了する。基本操作が動作することはユーザー確認済み。これは操作統合のPoCであり、水の構成則・
選択オブジェクトだけへの力の限定・長時間安定性・実機での30 fps達成を証明するものではない。

**実機合格条件**

- 1分以上のドラッグ操作で粒子全量をCPUへ読み戻さず、タップ時の選択結果だけを読み戻す。
- 粒子の変位が局所力として作用し、選択した物体を固定・剛体移動する挙動にならない。
- GPU複製後に粒子数と `objectId` が維持され、容量上限では複製失敗を画面に表示する。
- 30 fpsを目標に、対象端末で選択・ドラッグ・複製を確認する。Gate 1の数値条件も別に合格させる。

### Gate 3 — ゼリー状・塑性物体

- MLS-MPM の材料モデルで弾性体／塑性体を追加する。
- 物体 ID の選択、ドラッグ、複製を確認する。
- 液体・ゼリー・塑性物体を同一の粒子配列に置いたときの境界と安定性を検証する。
- ここでは剛体衝突、破砕、液体との濡れまで一度に実装しない。追加ごとに独立したシーンとテストを作る。

**コード実装**: 粒子ごとの材料指定と、柔らかいNeo-Hookean弾性クラスター、Snow型
弾塑性クラスターを同一粒子配列で計算するPoCを追加した。Snow型は2D極分解による回転応答、
主伸長の降伏射影、塑性体積 `Jp` の更新・硬化を行う。GPU複製はこの材料状態を含めて複製する。
これはGate 3の実装途中であり、実機合格ではない。材料間の明示的接触や摩擦もない。

**GPU smoke確認済み**: 2026-10-13のbenchmarkで45粒子・５モデル・８stepのCPU/GPU parity、
batch/単発 parity、pick/drag/clone/render/rollbackをApple Metal 3で確認した。
**次の受け入れ確認**: 弾性体と塑性体の異なる配置・負荷で共有grid上の挙動を検査し、
繰返し押し込み後の `Jp` と変形、複製後の材料モデル・`Jp`・`objectId` をWebGPU実機で確認する。

### Gate 4 — 水・油・弾性小石の混在

- 水と油を別材料として扱い、密度差と界面の維持方法を比較する。
- 粉体構成則はsolverに残すが、現在のデモでは弾性小石群に置き換えた。粒状材料の実用化は別途検証する。
- 空気は初期 PoC では粒子を満たす気体ではなく、自由表面の外側の周囲として扱う。気体の明示的シミュレーションが必要になった時点で別途設計する。
- 混和、分離、浮沈、粉の沈降、数分間の粒子・質量安定性を個別の合格条件にする。

**コード試作**: `/labs/mpm/kernels` に水・油と弾性小石の混在シーンを実装した。水・油は
`lambda * min(J - 1, 0) * I` の体積応力だけを持ち、せん断応力を持たない。基準密度と粒子体積から
粒子質量を変える。2026-10-14の初期sceneは水2,000・油1,500・小石50個（各3粒子）・
6×4 nodeの破断solid24粒子、合計3,674 active particles。固体粒子の参照面積は100、
Neo-Hookean粒子massは4。液体粒子の参照面積は100から400へさらに4倍とし、
総参照面積は水800,000・油600,000（合計1.4M world-area units）、総質量は水16,000・油9,600とした。
水・油のEOS係数は4倍（160,000・120,000）にし、
別個のphase-contact separation biasを追加した。これらは圧縮抵抗・界面接触の試作であり、
scene-scale挙動の実機受け入れは未完了である。
液体間隔18 world units、粒子数、初期位置は維持する。
小石はlambda 20・mu 10のNeo-Hookean材料を割り当てた三頂点の正三角形で、
8列×7行（最終行2個）に中心間隔150 world unitsで配置する。各objectIdは個別で3〜52、
辺長・水平幅は132 world units（計算枠幅の6%）。各小石の3辺を位置制約し、
小石同士はSAT法線接触、水・油は相別gridで法線impulseを解く。
液体と三角形小石は距離場で接触し、法線反力を小石頂点にも返す。
surface/particle markerの表示面積は物理面積とは分離して2倍にし、優勢相の色で表示する。
初回 CPU/GPU 比較は水・油と中央小石の局所粒子サンプルだけを読み戻し、
明示的な一時停止状態確認は従来どおり全量を確認する。
性能欄には描画FPS、step/s、実効時間倍率、要求・完了・未処理のsimulation duration、submit換算particle-steps/s、
CPU batch submit平均とqueue完了待ちを表示する。水・油は局所液体密度に基づく相対沈降・浮上の近似補正を行い、
初回 CPU/GPU 比較サンプルに両相の接触近傍を含める。
GPU queueに未完了の仕事を積み続けないよう、queue fence完了後に次frameを送信する。

**旧シーンでの確認済みGPU検証**: ローカルデスクトップ Chrome でshader compile、初回 CPU/GPU 比較、
粉体を含む20,000粒子混合シーンを既定重力90で60 simulated seconds実行し、全粒子状態を30秒ごとに確認した。
この長時間試験と性能A/Bは小石への置換前のシーンに対する結果である。66-unit現シーンではGPU shader compile、
乱数初速を含む局所 CPU/GPU 比較、８step batch とGPU pass timing、45粒子の５材料 regression を確認した。
GPU batch timing の測定値は性能資料を参照する。これは長時間弾性復元、頂点間の連続体変形、
接触後のscene-scale運動量・貫入を検証するものではない。
**既知の制限**: Android/iOS実機、5分以上の熱・持続性能、小石の長時間弾性復元は未確認。
水・油は別々のgrid速度場を持ち、法線接触を行うが、静的な重なりの位置分離は保証しない。
液体–小石と小石–小石の法線接触、および各小石の辺長制約は限定的な離散近似である。
接線摩擦、表面張力、濡れ、完全な非混和性、連続衝突検出はない。
各小石は3粒子・約6.6セル幅で、長時間の形状保持や連続体としての復元は未確認。
局所密度補正も浮沈を促す近似で、境界維持や安定した相分離を保証しない。
粉体モデルは圧密・凝集・実材料の校正を含まないため、
現段階でGate 4合格とはしない。

**判定**: 水・油の分離や粉体挙動に過大な複雑さが必要なら、MLS-MPM コアを全面拡張せず、別の界面モデルまたはハイブリッド方式と比較する。

### Gate 5 — モバイル持続性能と製品統合（後続のStage 5とは別）

- Android Chrome と WebGPU 対応 iOS Safari の実機で、静置、傾斜、ドラッグ、複製を含む 5 分以上の連続試験を行う。
- 30 fps を基準に、フレーム時間、GPU pass 時間、CPU 時間、粒子数、GPU buffer 使用量、発熱、メモリ推移を記録する。
- background / foreground、画面回転、WebGPU device loss 後の再初期化を試す。
- 非対応端末では既存エンジンへ戻し、PoC が起動不能でも β v0.2 の操作を失わないようにする。
- 実機合格後に限り、既存画面へ段階的に導入する。PoC の検証段階では既存 `src/routes/+page.svelte` を変更しない。

## 4. 初期PoC時の並行作業案（履歴）

以下はGate 0–4実装前に作った作業分割案であり、現在の担当割り当てや次の実施順ではない。
実装済み事項・現在の依存関係・推奨順は本書冒頭と各stage別ロードマップを参照する。

| 作業 | 独立した担当範囲 | 成果物 | 前提・境界 |
|---|---|---|---|
| A. GPU 操作 PoC | `src/lib/mpm/interaction/` | GPU picking、drag command、GPU clone、合成粒子でのテスト | 固定済み `MpmBackend` / buffer layout に従う。MLS-MPM kernel は変更しない |
| B. MLS-MPM reference と物理テスト | `src/lib/mpm/reference/` | 2D 更新式、CPU reference、境界・質量・材料モデルのテスト | UI、GPU device 管理、WGSL ファイルは変更しない |
| C. WGSL 数値カーネル | `src/lib/mpm/kernels/` | P2G 集約 microbenchmark、格子更新、G2P kernel、精度測定 | 共有 buffer layout に従う。最初は水一材料。操作コードは変更しない |
| D. WebGPU 対応・ライフサイクル | `src/lib/mpm/platform/` | capability probe、device loss / dispose / restore、端末計測の記録形式 | 物理式・particle layout・既存トップ画面は変更しない |
| E. 統合担当 | `src/routes/labs/mpm/+page.svelte` と共通契約 | PoC 画面、backend 選択、成果物の接続 | A-D の契約を変更しない。競合を解消し、対象端末で統合検証する |

### 並行実行の依存関係

```text
共有型・WGSL layout・合格条件を凍結
        ├── A. GPU 操作 PoC ──────────────┐
        ├── B. MLS-MPM reference ──┐      │
        ├── C. P2G/G2P microbench ─┴──────┤
        └── D. WebGPU platform probe ──────┤
                                           └── E. 統合・実機ゲート
                                                 ├── water vertical slice
                                                 ├── gel / plastic
                                                 └── water / oil / powder
```

B と C は物理式・数値精度を共通の小さなテストベクトルで合わせるが、ファイルは分離する。A は合成粒子だけで操作系を先に進めるため、MLS-MPM の実装待ちにならない。D は対象ブラウザーと device loss の制約を早く発見し、WebGPU が使えない場合のフォールバック判断を独立して報告する。

全サブエージェントに共通する禁止範囲:

- 他担当のディレクトリ、`src/routes/+page.svelte`、`package.json`、共有契約を無断変更しない。
- ライセンス未確認コードをコピーしない。参考実装からコードを取り込む場合は、元 repository のライセンスと同梱物を確認し、必要な attribution を保持する。
- 性能を実機計測せず「モバイルで高速」と結論しない。

## 5. 主要な技術リスクと判断

- **GPU scatter 集約**: P2G の float 加算をどう集約するかが最初の数値・性能リスク。固定小数点 atomic の誤差と上限を測る。
- **粒子選択の意味**: MLS-MPM の液体粒子群はセル CA の連結成分と同じではない。流体操作と固体グループ操作を分ける。
- **複製容量**: GPU 上の可変粒子数、空き slot、失敗通知を最初に設計する。複製時だけ全状態を CPU にコピーする抜け道は作らない。
- **複数材料**: MLS-MPM を選ぶだけでは水・油の非混和、粉体、気体の相互作用は得られない。単一水から段階的に加える。
- **WebGPU 対応差**: iOS の対応 OS と Android GPU に制約がある。PoC は `navigator.gpu` と adapter の両方を実機確認し、非対応時は既存版へ戻す。
- **GPU メモリ・context loss**: 長時間操作、バックグラウンド復帰、端末発熱を含む soak test を統合前の必須ゲートにする。

## 6. 参照資料

- [MLS-MPM 論文: A Moving Least Squares Material Point Method with Displacement Discontinuity and Two-Way Rigid Body Coupling](https://yuanming.taichi.graphics/publication/2018-mlsmpm/mls-mpm-cpic.pdf)
- [WebGPU-Ocean](https://github.com/matsuoka-601/WebGPU-Ocean) — MLS-MPM / SPH の WebGPU 参考実装。依存ライブラリではなく、コード採用時は MIT 条件と移植範囲を確認する。
- [jeantimex/fluid](https://github.com/jeantimex/fluid) — WebGPU の FLIP/PIC 比較対象。
- [WebGPU 実装状況](https://github.com/gpuweb/gpuweb/wiki/Implementation-Status)
- [Apple Safari 26 Release Notes](https://developer.apple.com/documentation/safari-release-notes/safari-26-release-notes)
