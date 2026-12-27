import json
import subprocess
import requests
from pathlib import Path
from collections import Counter

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

LABEL_MAP = {
    "0_1": 0,  # Unknot
    "3_1": 1,  # Trefoil
    "4_1": 2,  # Figure-eight
    "5_2": 3,  # Three-twist / complex (includes 6_1)
}

def classify_knot_string(kstr):
    """Maps KnotProt column 4 strictly to the highest-complexity knot present."""
    if "5.2" in kstr or "6.1" in kstr:
        return "5_2"
    if "4.1" in kstr:
        return "4_1"
    if "3.1" in kstr:
        return "3_1"
    return None

def fetch_all_knotprot_knotted():
    url = "https://knotprot.cent.uw.edu.pl/browse/?raw=1"
    print(f"[KnotProt] Downloading full raw catalog from {url} ...")
    r = requests.get(url, timeout=60)
    r.raise_for_status()

    by_class = {"3_1": [], "4_1": [], "5_2": []}
    seen = set()
    for line in r.text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(";")
        if len(parts) < 4:
            continue
        pdb_id = parts[0].strip().upper()
        chain = parts[1].strip()
        sk_flag = parts[2].strip().upper()
        knot_str = parts[3].strip()
        if "K" not in sk_flag or not knot_str:
            continue
        top = classify_knot_string(knot_str)
        if not top:
            continue
        key = (pdb_id, chain)
        if key not in seen:
            seen.add(key)
            by_class[top].append((pdb_id, chain))

    for k, v in by_class.items():
        print(f"  -> {k}: {len(v)} unique knotted (K) chain entries")
    return by_class

def fetch_sequences_from_rcsb(pdb_chain_list, topology_label, label_idx, min_len=40, max_len=1200):
    unique_pdbs = list({pdb for pdb, _ in pdb_chain_list})
    chain_lookup = {}
    for pdb, ch in pdb_chain_list:
        chain_lookup.setdefault(pdb, set()).add(ch)

    records = []
    batch_size = 50
    gql = """
    query($ids: [String!]!) {
      entries(entry_ids: $ids) {
        rcsb_id
        polymer_entities {
          entity_poly { pdbx_seq_one_letter_code_can }
          rcsb_polymer_entity_container_identifiers { auth_asym_ids }
        }
      }
    }
    """
    for i in range(0, len(unique_pdbs), batch_size):
        batch = unique_pdbs[i:i + batch_size]
        try:
            resp = requests.post(
                "https://data.rcsb.org/graphql",
                json={"query": gql, "variables": {"ids": batch}},
                timeout=30
            )
            if resp.status_code != 200:
                continue
            data = resp.json().get("data", {}).get("entries") or []
            for entry in data:
                if not entry:
                    continue
                pdb_id = entry["rcsb_id"].upper()
                wanted_chains = chain_lookup.get(pdb_id, set())
                for pe in entry.get("polymer_entities") or []:
                    if not pe or not pe.get("entity_poly"):
                        continue
                    seq = (pe["entity_poly"].get("pdbx_seq_one_letter_code_can") or "").replace("\n", "").strip()
                    chains = pe.get("rcsb_polymer_entity_container_identifiers", {}).get("auth_asym_ids") or []
                    matched = [c for c in chains if c in wanted_chains]
                    if not matched:
                        continue
                    if min_len <= len(seq) <= max_len and set(seq).issubset(set("ACDEFGHIKLMNPQRSTVWY")):
                        ch = matched[0]
                        records.append({
                            "id": f"{pdb_id}_{ch}",
                            "pdb_id": pdb_id,
                            "chain": ch,
                            "topology": topology_label,
                            "label": label_idx,
                            "sequence": seq,
                            "source": "KnotProt+RCSB"
                        })
        except Exception as e:
            print(f"  [!] Batch error: {e}")

    print(f"  -> Retrieved {len(records)} clean sequences for {topology_label}")
    return records

def fetch_rcsb_unknots(target_count=1200, min_len=60, max_len=900, exclude_pdbs=None):
    exclude_pdbs = exclude_pdbs or set()
    print(f"[RCSB PDB] Searching for {target_count} unknot candidates ...")
    query = {
        "query": {
            "type": "group",
            "logical_operator": "and",
            "nodes": [
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_entry_info.resolution_combined",
                        "operator": "less_or_equal",
                        "value": 2.5
                    }
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "entity_poly.rcsb_sample_sequence_length",
                        "operator": "range",
                        "value": {"from": min_len, "to": max_len}
                    }
                }
            ]
        },
        "return_type": "polymer_entity",
        "request_options": {"paginate": {"start": 0, "rows": target_count}}
    }
    r = requests.post("https://search.rcsb.org/rcsbsearch/v2/query", json=query, timeout=30)
    r.raise_for_status()
    entity_ids = [h["identifier"] for h in r.json().get("result_set", [])]

    records = []
    batch_size = 100
    gql = """
    query($ids: [String!]!) {
      polymer_entities(entity_ids: $ids) {
        rcsb_id
        entity_poly { pdbx_seq_one_letter_code_can }
        rcsb_polymer_entity_container_identifiers { auth_asym_ids }
      }
    }
    """
    for i in range(0, len(entity_ids), batch_size):
        batch = entity_ids[i:i + batch_size]
        resp = requests.post(
            "https://data.rcsb.org/graphql",
            json={"query": gql, "variables": {"ids": batch}},
            timeout=30
        )
        if resp.status_code != 200:
            continue
        for ent in resp.json().get("data", {}).get("polymer_entities", []):
            if not ent or not ent.get("entity_poly"):
                continue
            pdb_id = ent["rcsb_id"].split("_")[0].upper()
            if pdb_id in exclude_pdbs:
                continue
            seq = (ent["entity_poly"].get("pdbx_seq_one_letter_code_can") or "").replace("\n", "").strip()
            chains = ent.get("rcsb_polymer_entity_container_identifiers", {}).get("auth_asym_ids", ["A"])
            if min_len <= len(seq) <= max_len and set(seq).issubset(set("ACDEFGHIKLMNPQRSTVWY")):
                records.append({
                    "id": f"{pdb_id}_{chains[0]}",
                    "pdb_id": pdb_id,
                    "chain": chains[0],
                    "topology": "0_1",
                    "label": 0,
                    "sequence": seq,
                    "source": "RCSB_PDB"
                })
    print(f"  -> Fetched {len(records)} clean 0_1 candidates")
    return records

def run_mmseqs_clustering(raw_records, min_seq_id=0.30):
    fasta_path = DATA_DIR / "raw_bioknot.fasta"
    with open(fasta_path, "w") as f:
        for rec in raw_records:
            f.write(f">{rec['id']}|{rec['topology']}\n{rec['sequence']}\n")

    out_prefix = DATA_DIR / "mmseqs_out"
    tmp_dir = DATA_DIR / "mmseqs_tmp"
    cmd = [
        "mmseqs", "easy-cluster",
        str(fasta_path), str(out_prefix), str(tmp_dir),
        "--min-seq-id", str(min_seq_id), "-c", "0.8", "--cov-mode", "0"
    ]
    subprocess.run(cmd, check=True)

    rep_ids = set()
    with open(DATA_DIR / "mmseqs_out_rep_seq.fasta") as f:
        for line in f:
            if line.startswith(">"):
                rep_ids.add(line[1:].strip().split("|")[0])

    clustered = [r for r in raw_records if r["id"] in rep_ids]
    print(f"[MMseqs2] Reduced {len(raw_records)} -> {len(clustered)} non-redundant sequences ({int(min_seq_id*100)}% ID)")
    return clustered

if __name__ == "__main__":
    by_class = fetch_all_knotprot_knotted()
    knotted = []
    for top in ["3_1", "4_1", "5_2"]:
        knotted.extend(fetch_sequences_from_rcsb(by_class[top], top, LABEL_MAP[top]))

    knotted_pdb_ids = {r["pdb_id"] for r in knotted}
    unknots = fetch_rcsb_unknots(target_count=1200, exclude_pdbs=knotted_pdb_ids)

    raw_all = knotted + unknots
    clustered = run_mmseqs_clustering(raw_all, min_seq_id=0.30)

    out_path = DATA_DIR / "bioknot_clustered_30id.json"
    with open(out_path, "w") as f:
        json.dump(clustered, f, indent=2)

    print(f"\nSaved {len(clustered)} non-redundant sequences to {out_path}")
    print("Class distribution:", dict(Counter(r["topology"] for r in clustered)))
