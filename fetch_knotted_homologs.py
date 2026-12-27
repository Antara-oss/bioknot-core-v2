import json, urllib.request, urllib.parse
from concurrent.futures import ThreadPoolExecutor

with open("data/bioknot_rare_expanded_70id.json") as f:
    existing = json.load(f)
with open("data/unknots_extra_509.json") as f:
    unknots = json.load(f)

seen_seqs = {r["sequence"].strip().upper() for r in existing + unknots}
seen_ids = {(r.get("pdb_id") or r.get("uniprot_id") or "").upper() for r in existing + unknots}

TARGETS = {"3_1": 186, "4_1": 57, "5_2": 45}
EXTRA = {k: [] for k in TARGETS}

def get_json(url, timeout=10):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode())

def get_uniprot_from_pdb(pdb_id):
    try:
        d = get_json(f"https://data.rcsb.org/rest/v1/core/polymer_entity/{pdb_id}/1")
        accs = d.get("rcsb_polymer_entity_container_identifiers", {}).get("uniprot_ids", [])
        return accs[0] if accs else None
    except Exception:
        return None

def get_gene_or_family_query(acc):
    try:
        d = get_json(f"https://rest.uniprot.org/uniprotkb/{acc}.json")
        # Try Pfam / InterPro cross-ref first for true homologous family expansion
        for xref in d.get("uniProtKBCrossReferences", []):
            if xref.get("database") == "Pfam" and xref.get("id"):
                return f"(xref:pfam-{xref['id']})"
        # Fallback to protein recommended name
        name = (d.get("proteinDescription", {})
                 .get("recommendedName", {})
                 .get("fullName", {})
                 .get("value", ""))
        if name:
            return f'(protein_name:"{name}")'
    except Exception:
        pass
    return None

def fetch_uniprot_homologs(query_str, limit=40):
    q = urllib.parse.quote(f"{query_str} AND length:[60 TO 600]")
    url = f"https://rest.uniprot.org/uniprotkb/search?query={q}&format=json&size={limit}&fields=accession,sequence"
    try:
        d = get_json(url, timeout=15)
        out = []
        for res in d.get("results", []):
            acc = res.get("primaryAccession", "").upper()
            seq = res.get("sequence", {}).get("value", "").strip().upper()
            if acc and seq and (60 <= len(seq) <= 600) and not (set(seq) - set("ACDEFGHIKLMNPQRSTVWY")):
                out.append((acc, seq))
        return out
    except Exception:
        return []

for topo, need in TARGETS.items():
    print(f"\n--- Expanding {topo} (need +{need}) ---")
    seeds = [r for r in existing if r.get("topology") == topo]
    used_queries = set()

    for s in seeds:
        if len(EXTRA[topo]) >= need:
            break
        acc = s.get("uniprot_id") or (get_uniprot_from_pdb(s["pdb_id"]) if s.get("pdb_id") else None)
        if not acc:
            continue
        qstr = get_gene_or_family_query(acc)
        if not qstr or qstr in used_queries:
            continue
        used_queries.add(qstr)

        hits = fetch_uniprot_homologs(qstr, limit=40)
        for h_acc, h_seq in hits:
            if len(EXTRA[topo]) >= need:
                break
            if h_acc in seen_ids or h_seq in seen_seqs:
                continue
            seen_ids.add(h_acc)
            seen_seqs.add(h_seq)
            EXTRA[topo].append({
                "uniprot_id": h_acc,
                "topology": topo,
                "sequence": h_seq,
                "source": f"UniProt_Pfam_homolog:{qstr}",
                "seed_ref": s.get("pdb_id") or acc
            })
        if len(EXTRA[topo]) % 20 == 0 or len(EXTRA[topo]) >= need:
            print(f"  {topo}: {len(EXTRA[topo])}/{need} fetched...")

    print(f"  Finished {topo}: {len(EXTRA[topo])}/{need}")

all_extra_knotted = EXTRA["3_1"] + EXTRA["4_1"] + EXTRA["5_2"]
with open("data/knotted_extra_288.json", "w") as f:
    json.dump(all_extra_knotted, f, indent=2)

merged = existing + unknots + all_extra_knotted
with open("data/bioknot_1500.json", "w") as f:
    json.dump(merged, f, indent=2)

from collections import Counter
counts = Counter(r["topology"] for r in merged)
print(f"\nSaved data/bioknot_1500.json | Total: {len(merged)}")
for k in ["0_1", "3_1", "4_1", "5_2"]:
    print(f"  {k}: {counts[k]}")
