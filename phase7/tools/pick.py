#!/usr/bin/env python3
"""Small decisions for the server queue, from result JSONs (never from Video2 GT).

  pick.py scheme          -> best W8A8 calibration scheme by calib agreement F1 (tfe|tf|pct)
  pick.py mp-names <k>    -> writes work/ptq/mp/a16_k<k>.json (top-k most damaging activations) and prints its path
"""
import json
import sys

import bee_common as bc

OUT = bc.ROOT / "work/ptq"


def scheme():
    s = json.loads((OUT / "sweep/sweep.json").read_text())
    cand = {"tfe": "w8a8_tfe", "tf": "w8a8_tf", "pct": "w8a8_pct9999"}
    ok = {k: s[v]["agree"]["agree_f1"] for k, v in cand.items() if v in s and "agree" in s[v]}
    print(max(ok, key=ok.get))


def mp_names(k, sch):
    r = json.loads((OUT / "sens" / f"sens_{sch}.json").read_text())
    rank = sorted(r["only_on"], key=lambda n: r["only_on"][n]["obj_sqnr"])
    p = OUT / "mp" / f"a16_{sch}_k{k}.json"
    bc.write_json(p, rank[:k])
    print(p)


if __name__ == "__main__":
    if sys.argv[1] == "scheme":
        scheme()
    elif sys.argv[1] == "mp-names":
        mp_names(int(sys.argv[2]), sys.argv[3])
