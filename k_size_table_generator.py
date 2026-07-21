from k_size import jordan_totient, general_k_size
import csv
import itertools
import pandas as pd


## Parametres d'entree du systeme (N**D)

N = 2          ## Taille du systeme, doit etre paire
D = 2          ## Dimension du systeme


def generate_table(N, D, filename="block_sizes.csv"):
    
    rows = []
    max_Ne = 2 * (N ** D)
 
    for N_e in range(0, max_Ne + 1):
        for S_z in range(-N_e, N_e + 1, 2):
            for K in itertools.product(range(N), repeat=D):
                
                val = general_k_size(N, N_e, S_z, list(K))

                if val is None:
                    continue
 
                size = round(val)

                rows.append({"N_e": N_e, "S_z": S_z, **{f"K_{i+1}": K[i] for i in range(D)}, "block_size": size})
    
    fieldnames = ["N_e", "S_z"] + [f"K_{i+1}" for i in range(D)] + ["block_size"]
 
    with open(filename, "w", newline="") as f:

        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
 
    return rows
 

rows = generate_table(N, D)

df = pd.DataFrame(rows)
df = df.sort_values(["N_e", "S_z"] + [f"K_{i+1}" for i in range(D)]).reset_index(drop=True)
 
pd.set_option("display.max_rows", None)
pd.set_option("display.width", 120)

print(df.to_string(index=False))

