import re, ast, sys
for f in sys.argv[1:]:
    print("==", f)
    for line in open(f):
        if line.startswith("{"):
            line = re.sub(r"np\.float64\(([^)]*)\)", r"\1", line)
            r = ast.literal_eval(line)
            b = r.get('basis', r.get('kind'))
            d = r.get('delta', r.get('value'))
            print(f"  {b:8s} delta={d:<7g} kept_max={r['kept_max']:.3f} kept_mean={r['kept_mean']:.3f} err_t={r['err_t']:.4f} err_E={r['err_E']:.4f}")
        elif not line.startswith("lowest") and not line.startswith("single"):
            print(" ", line.strip()[:260])
