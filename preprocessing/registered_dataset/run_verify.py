import json
from concurrent.futures import ProcessPoolExecutor, as_completed

import paths
from verify import DST, verify


if __name__ == "__main__":
    pats = sorted(p.parent.name for p in DST.glob("*/provenance.json"))
    res = {}
    with ProcessPoolExecutor(6) as ex:
        for f in as_completed([ex.submit(verify, p) for p in pats]):
            try:
                p, n, probs = f.result()
                res[p] = probs
            except Exception as e:
                print("ERROR", repr(e), flush=True)
    json.dump(res, open(paths.WORK / "verify_results.json", "w"), indent=1)
    print(
        "verified",
        len(res),
        "patients; with problems:",
        {p: v for p, v in res.items() if v},
        flush=True,
    )
