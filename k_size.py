import numpy as np
from math import comb, gcd, prod
from sympy import divisors, mobius, factorint
from functools import reduce
import time


## Parametres d'entree 

# N represente le nombre de sites du systeme (entier pair)
# N_e represente le nombre total d'electrons (entier pair)
# Sz represente le spin total en z du systeme (entier)
# K represente le vecteur moment total du systeme (en multiples de pi), la dimension du vecteur representant la dimension du systeme

N = 4
N_e = 4
S_z = 0
K = [0, 0]


def jordan_totient(n, k):
   
    result = n**k

    for p in factorint(n):

        result *= (1 - 1/p**k)

    return int(result)


def general_k_size(N, N_e, S_z, K):

    D = len(K)

    K = [k % 2 for k in K]

    if N_e > 2*(N**D) or abs(S_z) > N_e or (N_e % 2 == 0 and S_z % 2 == 1) or (N_e % 2 == 1 and S_z % 2 == 0):
        print("Les parametres entres ne sont pas physiques.")
        return

    n_up = (N_e + S_z) // 2
    n_down = (N_e - S_z) // 2

 
    if n_up < 0 or n_down < 0:
        print("Les parametres entres ne sont pas physiques.")
        return 

    q_float = [(N/2)*k for k in K]
    q_round = [round(x) for x in q_float]

    tol = 1e-12

    for x, r in zip(q_float, q_round):
        if abs(x - r) > tol:
            print("Les paramètres entrés ne sont pas physiques.")
            return

    q = [int(r) for r in q_round]
    
    total = 0

    for d in divisors(N):

        if (n_up*d) % N == 0 and (n_down*d) % N == 0:
        
            r = N // d
            g = reduce(gcd, (int(x) for x in q))
            s = r // gcd(int(r), g)     
        
            binom_1 = comb(d * N**(D-1), n_up*d // N)
            binom_2 = comb(d * N**(D-1), n_down*d // N)
            mu = mobius(s)
            J_1 = jordan_totient(r, D)
            J_2 = jordan_totient(s, D)

            total += (-1)**((n_up + n_down + (d*(n_up+n_down)) // N)) * binom_1 * binom_2 * mu * J_1 / J_2
    
    return total/(N**D)

if __name__ == "__main__":

    taille = general_k_size(N, N_e, S_z, K)

    if not taille == None:
        print(f"Pour un systeme de dimension {len(K)} a {N**(len(K))} sites, la taille du bloc N_e = {N_e}, S_z = {S_z} et K = {K} est de {taille}.")


