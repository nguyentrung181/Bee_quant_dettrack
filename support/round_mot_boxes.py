import argparse
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--inp", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--box-cols", type=int, nargs=4, default=[2, 3, 4, 5])
    return p.parse_args()


def main():
    args = parse_args()
    lines = []
    for line in Path(args.inp).read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [x.strip() for x in line.replace(" ", ",").split(",") if x.strip() != ""]
        for col in args.box_cols:
            if col < len(parts):
                parts[col] = str(int(round(float(parts[col]))))
        lines.append(",".join(parts))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    print(f"Rounded MOT boxes: {args.inp} -> {out}")


if __name__ == "__main__":
    main()
