# 基準として凍結した試作

- `mac-apic.record16.mjs` は、台帳の記録15・16の数値を出した時点の `../mac-apic.mjs` そのものである
  （md5 `1094ad1ace2e7c169603474df2424430`）。編集しない。
- `mac-apic.record19.mjs` は、台帳の記録17〜19の時点の `../mac-apic.mjs` そのものである
  （md5 `cbc2a0e7dbeb481f19a0ab56b1557d6d`）。記録17で速くした版で、計算の結果は `record16` と同じ。編集しない。
  記録22（円い容器、入口と出口、複数スレッド）の変更が、四角の容器で管を使わないときの計算を
  1ビットも変えていないことの確認に使う（`../check-solver.mjs` の 1.）。
- 使い道は、試作を変えたときに計算の中身が変わっていないことの確認と、変更の前後の所要時間の比較である。

```sh
node scripts/implicit-pressure/compare-solvers.mjs          # 同じ計算か（same）と所要時間（time）。基準は record16
node scripts/implicit-pressure/compare-solvers.mjs same reference/mac-apic.record19.mjs
node scripts/implicit-pressure/compare-solvers.mjs time reference/mac-apic.record19.mjs
node scripts/implicit-pressure/check-solver.mjs             # 記録22の検査（四角の一致、円、管、スレッド）
```

- 経緯と読み方は `docs/LEDGER-POWDER-PLAY.md` の記録17・記録22にある。
