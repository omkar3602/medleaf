"""Downloads one current prescription label per drug from openFDA (no key needed) into .local/labels/.

    python -m medleaf.fetch
"""
import json
import time
from pathlib import Path

import httpx

from .common import DRUGS

OUT = Path(__file__).parents[1] / ".local" / "labels"
API = "https://api.fda.gov/drug/label.json"


def best(results, name):
    """The newest prescription label whose generic name is exactly this drug (not a combination), with the most sections."""
    def single(g):          # "METFORMIN HYDROCHLORIDE" counts; "METFORMIN AND SITAGLIPTIN" doesn't
        g = g.lower()
        return g.startswith(name) and not any(s in g[len(name):] for s in (" and ", "/", ",", ";", "-"))
    exact = [r for r in results if any(single(g) for g in r.get("openfda", {}).get("generic_name", []))
             and "HUMAN PRESCRIPTION DRUG" in r.get("openfda", {}).get("product_type", [])]
    pool = exact or results
    return max(pool, key=lambda r: (len(r), r.get("effective_time", "")))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=60) as http:
        for group, names in DRUGS.items():
            for name in names:
                path = OUT / f"{name.replace(' ', '_')}.json"
                if path.exists():
                    continue
                r = http.get(API, params={"search": f'openfda.generic_name:"{name}"', "limit": 50})
                r.raise_for_status()
                label = best(r.json()["results"], name)
                label["medleaf_group"], label["medleaf_drug"] = group, name
                path.write_text(json.dumps(label))
                print(name, label["openfda"].get("brand_name", ["?"])[0], label.get("effective_time"), flush=True)
                time.sleep(0.4)


if __name__ == "__main__":
    main()
