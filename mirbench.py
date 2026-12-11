import pandas as pd
from miRBench.encoder import get_encoder
from miRBench.predictor import get_predictor
import tracemalloc
import time

interval = 20
predictor_name = "miRBind_Klimentova2022"
COMPLEMENT = str.maketrans("ACGU", "UGCA")


def revcomp(s: str) -> str:
    return s[::-1].translate(COMPLEMENT)

mirnas = {}
name = None
with open("100_mirnas.fa") as fa:
    for line in fa:
        line = line.strip()
        if line.startswith(">"):
            name = line[1:].split()[0]
        elif name and name.startswith("hsa-"):
            mirnas[name] = line.upper().replace("T", "U")

sites = {}
for mir_name, seq in mirnas.items():
    sites.setdefault(revcomp(seq[1:8]), []).append(mir_name)

start = time.time()
tracemalloc.start()

rows = []
seen = set()
with open("UTR_Sequences.txt") as utr_file:
    next(utr_file)
    for line in utr_file:
        refseq, _, gene, species, utr = line.rstrip("\n").split("\t")[:5]
        utr = utr.replace("-", "").upper().replace("T", "U")
        if species != "9606" or (gene, utr) in seen:
            continue
        seen.add((gene, utr))

        for i in range(len(utr) - 6):
            k7 = utr[i : i + 7]
            if k7 in sites:
                kind = "8mer" if utr[i + 7 : i + 8] == "A" else "7mer-m8"
                window = utr[max(0, i - interval) : i + 7 + interval]
                for mir_name in sites[k7]:
                    rows.append((mir_name, refseq, gene, i + 1, kind, mirnas[mir_name], window))

# score with miRBench
df = pd.DataFrame(
    rows,
    columns=["miRNA", "refseq_id", "gene", "position", "kind", "noncodingRNA", "target_window"],
)
if not df.empty:
    encoder = get_encoder(predictor_name)
    predictor = get_predictor(predictor_name)
    df["score"] = predictor(encoder(df, miRNA_col="noncodingRNA", gene_col="target_window"))
else:
    df["score"] = []


with open("mirbench_output.txt", "w") as out:
    out.write("miRNA\trefseq_id\tgene\tposition\tkind\tPrediction Score\n")
    for r in df.itertuples(index=False):
        out.write(f"{r.miRNA}\t{r.refseq_id}\t{r.gene}\t{r.position}\t{r.kind}\t{float(r.score):.4f}\n")

time.sleep(1)
end = time.time()
current, peak = tracemalloc.get_traced_memory()
print(f"Current memory usage: {current / 10**6:.2f} MB")
print(f"Peak memory usage: {peak / 10**6:.2f} MB")
tracemalloc.stop()

print(f"Total runtime of the program is {end - start} seconds")
