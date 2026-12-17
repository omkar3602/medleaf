"""Downloads one current prescription label per drug from openFDA (no key needed) into .local/labels/.

    python -m medleaf.fetch              download labels not yet here
    python -m medleaf.fetch --refresh    also replace any label openFDA has a newer version of (then rerun medleaf.index)
"""
import json
import re
import sys
import time
from pathlib import Path

import httpx

from .common import DRUGS

OUT = Path(__file__).parents[1] / ".local" / "labels"
API = "https://api.fda.gov/drug/label.json"


FOR = {"blood pressure": r"hypertension|blood pressure", "diabetes": r"glycemic|diabetes", "cholesterol": r"cholesterol|ldl|lipid",
       "blood thinners": r"stroke|thrombo|embol|myocardial infarction"}


def best(results, name, group=None):
    """The newest prescription label whose generic name is exactly this drug (not a combination), with the most sections."""
    def single(g):          # "METFORMIN HYDROCHLORIDE" counts; "METFORMIN AND SITAGLIPTIN" doesn't
        g = g.lower()
        return g.startswith(name) and not any(s in g[len(name):] for s in (" and ", "/", ",", ";", "-"))
    exact = [r for r in results if any(single(g) for g in r.get("openfda", {}).get("generic_name", []))
             and "HUMAN PRESCRIPTION DRUG" in r.get("openfda", {}).get("product_type", [])]
    if group:      # e.g. clonidine is also sold for ADHD; keep a label indicated for this group's condition
        exact = [r for r in exact if re.search(FOR[group], " ".join(r.get("indications_and_usage", [])), re.I)] or exact
    pool = exact or results
    return max(pool, key=lambda r: (len(r), r.get("effective_time", "")))


def main(refresh=False):
    OUT.mkdir(parents=True, exist_ok=True)
    changed = 0
    with httpx.Client(timeout=60) as http:
        for group, names in DRUGS.items():
            for name in names:
                path = OUT / f"{name.replace(' ', '_')}.json"
                old = json.loads(path.read_text()) if path.exists() else None
                if old and not refresh:
                    continue
                r = http.get(API, params={"search": f'openfda.generic_name:"{name}"', "limit": 50})
                r.raise_for_status()
                results = r.json()["results"]
                same = [x for x in results if old and x.get("set_id") == old.get("set_id")]
                label = max(same, key=lambda x: x.get("effective_time", "")) if same else best(results, name, group)
                label["medleaf_group"], label["medleaf_drug"] = group, name
                if old and (not same or label.get("effective_time", "") <= old.get("effective_time", "")):     # only newer versions of the same label
                    time.sleep(0.4)
                    continue
                path.write_text(json.dumps(label))
                changed += 1
                print(name, label["openfda"].get("brand_name", ["?"])[0], label.get("effective_time"), flush=True)
                time.sleep(0.4)
    print(changed, "labels new or updated")
    return changed


if __name__ == "__main__":
    main("--refresh" in sys.argv)
