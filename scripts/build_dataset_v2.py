import json
import urllib.request
from collections import Counter

KNOTPROT_URL = "https://knotprot.cent.uw.edu.pl/browse/?set=True&raw=1"
RCSB_GQL = "https://data.rcsb.org/graphql"
RCSB_SEARCH = "https://search.rcsb.org/rcsbsearch/v2/query"

def parse_dominant_knot(ktype: str):
    if not ktype:
        return None
    tokens = ktype.replace("+", "").replace("-", "").split()
    # Map by highest crossing number present in fingerprint (5.2 -> 5_2, 4.1 -> 4_1, 3.1 -> 3_1)
    if "5.2" in tokens:
        return "5_2"
    if "4.1" in tokens and "6.1" not in tokens:
        return "4_1"
    if tokens == ["3.1"] or (all(t == "3.1" for t in tokens) and len(tokens) >= 1):
        return "3_1"
    return None

def fetch_knotprot():
    print("[1/4] Fetching KnotProt 2.0 raw catalog...")
    req = urllib.request.Request(KNOTPROT_URL, headers={"User-Agent": "Mozilla/5.0"})
    text = urllib.request.urlopen(req, timeout=30).read().decode("utf-8", errors="ignore")
    chains = {}  # "PDB_CHAIN" -> topology
    all_knot_pdbs = set()
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split(";")]
        if len(parts) < 4:
            continue
        pdb_id, chain, kind, ktype = parts[0].upper(), parts[1], parts[2], parts[3]
        all_knot_pdbs.add(pdb_id)
        if kind != "K":
            continue
        topo = parse_dominant_knot(ktype)
        if topo:
            cid = f"{pdb_id}_{chain}"
            # Drop conflicting labels if any ever occur
            if cid in chains and chains[cid] != topo:
                chains.pop(cid)
            else:
                chains[cid] = topo
    print(f"  -> Found {len(chains)} clean knotted chains: {dict(Counter(chains.values()))}")
    return chains, all_knot_pdbs

def fetch_rcsb_sequences(pdb_ids, batch_size=200):
    query = """
    query($ids: [String!]!) {
      entries(entry_ids: $ids) {
        rcsb_id
        polymer_entities {
          entity_poly {
            pdbx_seq_one_letter_code_can
            rcsb_entity_polymer_type
          }
          rcsb_polymer_entity_container_identifiers {
            auth_asym_ids
          }
        }
      }
    }
    """
    seq_map = {}  # "PDB_CHAIN" -> seq
    pdb_list = sorted(set(pdb_ids))
    for i in range(0, len(pdb_list), batch_size):
        batch = pdb_list[i:i+batch_size]
        payload = json.dumps({"query": query, "variables": {"ids": batch}}).encode()
        req = urllib.request.Request(
            RCSB_GQL, data=payload,
            headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0"}
        )
        res = json.loads(urllib.request.urlopen(req, timeout=60).read())
        for entry in (res.get("data", {}).get("entries") or []):
            eid = entry["rcsb_id"].upper()
            for ent in (entry.get("polymer_entities") or []):
                ep = ent.get("entity_poly") or {}
                if ep.get("rcsb_entity_polymer_type") != "Protein":
                    continue
                seq = (ep.get("pdbx_seq_one_letter_code_can") or "").replace("\n", "").strip()
                if not (50 <= len(seq) <= 1020):
                    continue
                for cid in (ent.get("rcsb_polymer_entity_container_identifiers") or {}).get("auth_asym_ids") or []:
                    seq_map[f"{eid}_{cid}"] = seq
    return seq_map

def fetch_unknot_pdbs(exclude_pdbs, target=1300):
    print(f"[3/4] Querying RCSB PDB for ~{target} diverse unknotted candidates...")
    q = {
        "query": {
            "type": "group",
            "logical_operator": "and",
            "nodes": [
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.polymer_entity_count_protein", "operator": "equals", "value": 1}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.resolution_combined", "operator": "less_or_equal", "value": 2.0}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "entity_poly.rcsb_sample_sequence_length", "operator": "range", "value": {"from": 60, "to": 600}}}
            ]
        },
        "request_options": {
            "paginate": {"start": 0, "rows": target + 300},
            "results_content_type": ["experimental"]
        },
        "return_type": "entry"
    }
    req = urllib.request.Request(
        RCSB_SEARCH, data=json.dumps(q).encode(),
        headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0"}
    )
    res = json.loads(urllib.request.urlopen(req, timeout=60).read())
    pdbs = [r["identifier"].upper() for r in res.get("result_set", []) if r["identifier"].upper() not in exclude_pdbs]
    return pdbs[:target]

def main():
    knot_chains, all_knot_pdbs = fetch_knotprot()
    print("[2/4] Fetching sequences for KnotProt knotted chains via RCSB GraphQL...")
    knot_pdbs = [cid.split("_")[0] for cid in knot_chains]
    knot_seqs = fetch_rcsb_sequences(knot_pdbs)

    records = []
    seen_seqs = set()
    for cid, topo in knot_chains.items():
        seq = knot_seqs.get(cid)
        if seq and seq not in seen_seqs:
            seen_seqs.add(seq)
            records.append({"id": cid, "topology": topo, "sequence": seq, "source": "KnotProt2.0"})

    print(f"  -> Retrieved {len(records)} unique knotted sequences: {dict(Counter(r['topology'] for r in records))}")

    unknot_pdbs = fetch_unknot_pdbs(all_knot_pdbs, target=1300)
    unknot_seqs = fetch_rcsb_sequences(unknot_pdbs)
    added_01 = 0
    for pdb_id in unknot_pdbs:
        cid = f"{pdb_id}_A"
        seq = unknot_seqs.get(cid)
        if seq and seq not in seen_seqs:
            seen_seqs.add(seq)
            records.append({"id": cid, "topology": "0_1", "sequence": seq, "source": "RCSB_0_1"})
            added_01 += 1
    print(f"  -> Retrieved {added_01} unique unknotted (0_1) sequences.")

    # Merge any extra unique sequences from existing 70%-ID dataset
    old = json.load(open("data/bioknot_clustered_70id.json"))
    added_old = 0
    for r in old:
        if r["sequence"] not in seen_seqs:
            seen_seqs.add(r["sequence"])
            records.append({"id": r["id"], "topology": r["topology"], "sequence": r["sequence"], "source": "legacy_70id"})
            added_old += 1

    print(f"\n[4/4] Saved data/bioknot_raw_v2.json | Total N={len(records)} (+{added_old} from legacy_70id)")
    print("Final raw class counts:", dict(Counter(r["topology"] for r in records)))
    with open("data/bioknot_raw_v2.json", "w") as f:
        json.dump(records, f, indent=2)

if __name__ == "__main__":
    main()
