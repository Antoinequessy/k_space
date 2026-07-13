import numpy as np
from math import comb, gcd
from sympy import divisors, totient, mobius


## Parametres d'entree 

# N represente le nombre de sites du systeme (entier pair)
# N_e represente le nombre total d'electrons (entier pair)
# Sz represente le spin total en z du systeme (entier)
# K represente le moment total du systeme (un multiple de pi)

N = 4
N_e = 2
S_z = 0
K = 3/2


def k_size(N, N_e, S_z, K):

    while K >= 2:
        K -= 2

    while K < 0:
        K += 2

    if N_e > 2*N or abs(S_z) > N or (N_e % 2 == 0 and S_z % 2 == 1) or (N_e % 2 == 1 and S_z % 2 == 0):
        print("Les parametres entres ne sont pas physiques.")
        return

    n_up = (N_e + S_z) // 2
    n_down = (N_e - S_z) // 2

 
    if n_up < 0 or n_down < 0:
        print("Les parametres entres ne sont pas physiques.")
        return 

    q_float = N*K/2

    if abs(q_float - round(q_float)) > 1e-12:
        print("Les paramètres entrés ne sont pas physiques.")
        return

    q = int(round(q_float))
    
    total = 0

    for d in divisors(N):

        if (n_up*d) % N == 0 and (n_down*d) % N == 0:
        
            r = N // d
            s = r // gcd(int(r), int(q))        
        
            binom_1 = comb(d, n_up*d // N)
            binom_2 = comb(d, n_down*d // N)
            mu = mobius(s)
            phi_1 = totient(r)
            phi_2 = totient(s)

            total += (-1)**((n_up + n_down + (d*(n_up+n_down)) // N)) * binom_1 * binom_2 * mu * phi_1 / phi_2

    print(f"Pour un systeme a {N} sites, la taille du bloc N_e = {N_e}, S_z = {S_z} et K = {K:.3f} est de {total/N}.")
    
    return total/N

k_size(N, N_e, S_z, K)


