import json, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

with open("data/bioknot_rare_expanded_70id.json") as f:
    existing = json.load(f)
with open("data/unknots_extra_509.json") as f:
    added = json.load(f)

seen_ids = {r.get("pdb_id", "").upper() for r in existing + added if r.get("pdb_id")}
seen_seqs = {r["sequence"].strip().upper() for r in existing + added}
target = 509
need = target - len(added)
print(f"Already have {len(added)}/{target}. Fetching {need} more...")

def fetch_one(pid):
    try:
        url = f"https://data.rcsb.org/rest/v1/core/polymer_entity/{pid}/1"
        with urllib.request.urlopen(url, timeout=8) as r:
            ent = json.loads(r.read().decode())
        seq = ent.get("entity_poly", {}).get("pdbx_seq_one_letter_code_can", "").strip().upper()
        if not seq or not (60 <= len(seq) <= 450) or set(seq) - set("ACDEFGHIKLMNPQRSTVWY"):
            return None
        return (pid, seq)
    except Exception:
        return None

for start in [1200, 2400, 3600]:
    if len(added) >= target:
        break
    query = {
        "query": {
            "type": "group",
            "logical_operator": "and",
            "nodes": [
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.polymer_entity_count_protein", "operator": "equals", "value": 1}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "entity_poly.rcsb_sample_sequence_length", "operator": "range", "value": {"from": 60, "to": 450}}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.resolution_combined", "operator": "less_or_equal", "value": 2.5}}
            ]
        },
        "return_type": "entry",
        "request_options": {"paginate": {"start": start, "rows": 800}, "results_content_type": ["experimental"]}
    }
    req = urllib.request.Request(
        "https://search.rcsb.org/rcsbsearch/v2/query",
        data=json.dumps(query).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=20) as r:
        pdb_ids = [x["identifier"].upper() for x in json.loads(r.read().decode()).get("result_set", []) if x["identifier"].upper() not in seen_ids]

    with ThreadPoolExecutor(max_workers=10) as ex:
        for res in ex.map(fetch_one, pdb_ids):
            if len(added) >= target:
                break
            if res is None:
                continue
            pid, seq = res
            if pid in seen_ids or seq in seen_seqs:
                continue
            seen_ids.add(pid)
            seen_seqs.add(seq)
            added.append({"pdb_id": pid, "topology": "0_1", "sequence": seq, "source": "RCSB_extra_0_1"})
            if len(added) % 50 == 0 or len(added) == target:
                print(f"  Progress: {len(added)}/{target} unknots...")

with open("data/unknots_extra_509.json", "w") as f:
    json.dump(added, f, indent=2)
print(f"Done! Total extra 0_1 saved: {len(added)}/{target}")
