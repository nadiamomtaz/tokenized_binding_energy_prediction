# pip install ViennaRNA
import RNA
import tracemalloc
import time

interval = 20

#get reverse complement of the sequence
def revcomp(s):
    return s[::-1].translate(str.maketrans("ACGU", "UGCA"))

mirnas = {} #create a dictionary of miRNA name to their seq
name = None #create a name placeholder
for line in open("100_mirnas.fa"):
    line = line.strip()
    if line.startswith(">"):
        name = line[1:].split()[0]
    elif name.startswith("hsa-"): #only for humans
        mirnas[name] = line


sites = {}
for name, mir in mirnas.items(): #dictionary of target 7-mer mapped to miRNAs whose seed pairs with it
    sites.setdefault(revcomp(mir[1:8]), []).append(name)

start = time.time()
tracemalloc.start()

seen = set()
#scan the UTR file and calculate the energy at each site
with open("viennarna_output.txt", "w") as out:
    out.write("miRNA\trefseq_id\tgene\tposition\tkind\tBinding Energy (kcal/mol)\n")
    for line in list(open("UTR_Sequences.txt"))[1:]:
        refseq, gene_id, gene, species, utr = line.rstrip("\n").split("\t")[:5]
        if species != "9606":
            continue
        utr = utr.replace("-", "") #delete alignment gaps that allow this sequence to align with that of other species'
        if (gene, utr) in seen: #skip duplicate transcripts
            continue
        seen.add((gene, utr)) 
        for i in range(len(utr) - 6): #naive exact matching - not important that we don't use more efficient strats bc duplexfold is most costly by far
            k7 = utr[i:i + 7] 
            if k7 in sites:
                kind = "8mer" if utr[i + 7: i + 8] == "A" else "7mer-m8" #checks whether is 8mer or 7mer-m8
                window = utr[max(0, i - interval): i + 7 + interval]
                for name in sites[k7]:
                    energy = f"{RNA.duplexfold(window, mirnas[name]).energy:.1f}"
                    out.write(f"{name}\t{refseq}\t{gene}\t{i + 1}\t{kind}\t{energy}\n") #write out everything

time.sleep(1)
end = time.time()
current, peak = tracemalloc.get_traced_memory()
print(f"Current memory usage: {current / 10**6:.2f} MB")
print(f"Peak memory usage: {peak / 10**6:.2f} MB")
tracemalloc.stop()

print(f"Total runtime of the program is {end - start} seconds")
