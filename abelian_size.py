import itertools
import numpy as np
from math import comb

np.set_printoptions(precision=3, linewidth=150, suppress=True)


## Entree

#generator = np.array([[1, 0, 3, 2], [2, 3, 0, 1]])
#generator = np.array([[3,4,5,0,1,2],[1,2,0,4,5,3]])
#generator = np.array([[3,1,2,0],[0,2,1,3]])
generator = np.array([[0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15], [15, 11, 7, 3, 14, 10, 6, 2, 13, 9, 5, 1, 12, 8, 4, 0]])
#generator = np.array([[12, 8, 4, 0, 13, 9, 5, 1, 14, 10, 6, 2, 15, 11, 7, 3]])
#generator = np.array([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0]])
#generator = np.array([[1, 2, 3, 0]])
#generator = np.array([[1,2,0]])
#generator = np.array([[1,0,3,2],[2,3,0,1]])

# Parametres du systeme
N_e = 16
S_z = 0

# Parametres du sous-espace de Fock
n_up = (N_e + S_z) // 2
n_down = (N_e - S_z) // 2

ng, Ns = generator.shape
#print(f'N_sites == Ns = {Ns}')
#print(f'N_generators == ng = {ng}')



## Verifications des parametres d'entree

# Parametres physiquement possibles
assert (N_e + S_z) % 2 == 0
assert n_up <= Ns
assert n_down <= Ns

assert np.issubdtype(generator.dtype, np.integer)

# Coherence des generateurs
for ii in range(ng):
    assert Ns == len(np.unique(generator[ii, :]))
    assert np.all(generator[ii, :] >= 0)
    assert np.all(generator[ii, :] < Ns)

# Les generateurs doivent commuter
for i1 in range(ng):
    for i2 in range(ng):
        for jj in range(Ns):
            assert (generator[i1, generator[i2, jj]] == generator[i2, generator[i1, jj]]), "generators must define an abelian group"



## Ordre de chaque generateur

def permutation_power(perm, k):
    """
    Retourne la puissance k d'une permutation 
    perm, ce qui revient a appliquer k fois
    la permutation sur le systeme initial
    """
    
    result = np.arange(len(perm))
    for _ in range(k):
        result = perm[result]
    return result


def permutation_order(perm):
    """
    Retourne l'ordre d'une permutation 
    perm, soit le nombre de fois que
    la permutation doit etre appliquee
    avant de retrouver l'etat initial
    """

    
    result = np.arange(len(perm))
    for k in range(1, len(perm) + 1):
        result = perm[result]
        if np.array_equal(result, np.arange(len(perm))):
            return k
    raise ValueError("Impossible de trouver l'ordre.")

# Ordre du/des generateur(s)
orbitLength = [permutation_order(generator[ii]) for ii in range(ng)]
#print("\nOrdre des générateurs :", orbitLength)



## Elements du groupe

orbits = [range(L) for L in orbitLength]
group_coordinates = list(itertools.product(*orbits))
G = len(group_coordinates)
#print(f"\nNombre d'éléments du groupe : {G}")
#print(f"Coordonnées des éléments : {group_coordinates}")



## Construction des permutations du groupe

identity = np.arange(Ns)
group_permutations = []

# Application des permutations sur chaque element du groupe
for coordinates in group_coordinates:
    perm = identity.copy()
    for ii, power in enumerate(coordinates):
        perm = permutation_power(generator[ii], power)[perm]
    group_permutations.append(perm)

#print("\nEléments du groupe :")
#for coordinates, perm in zip(group_coordinates, group_permutations):
    #print(f"{coordinates} : {perm}")



# Cycles

def cycle_lengths(perm):
    """
    Retourne les longueurs des cycles 
    d'une permutation perm
    """

    n = len(perm)
    visited = np.zeros(n, dtype=bool)
    lengths = []
    for start in range(n):

        # Une longueur par cycle
        if visited[start]:
            continue
        length = 0
        jj = start

        # Nombre de permutations pour revenir au site initial
        while not visited[jj]:
            visited[jj] = True    # marque chaque element du cycle
            jj = perm[jj]
            length += 1
        lengths.append(length)

    return lengths



## Alpha_g(n)

def alpha_g(cycle_lens, Ns):
    """
    Cree la fonction generatrice du caractere
    alpha dans la base de Fock selon
    les longueurs de cycle (cycle_lens) et 
    le nombre de sites Ns
    """
    
    # Multiplication de chaque terme par coefficients
    poly = np.array([1.0])
    for l in cycle_lens:
        factor = np.zeros(l + 1)
        factor[0] = 1.0
        factor[l] = -((-1) ** l)
        poly = np.convolve(poly, factor)

    return np.real_if_close(poly)



## Caracteres de l'espace de Fock

alpha_up = np.zeros(G)
alpha_down = np.zeros(G)

for gg, perm in enumerate(group_permutations):

    # Creation de la fonction generatrice
    cycles = cycle_lengths(perm)
    poly = alpha_g(cycles, Ns)

    # Coefficient du terme en t**n_up ou t**n_down
    alpha_up[gg] = poly[n_up]
    alpha_down[gg] = poly[n_down]

    #print(f"g = {group_coordinates[gg]}, cycles = {cycles}, alpha_up = {alpha_up[gg]:g}, alpha_down = {alpha_down[gg]:g}\n")



## Dimensions des sous-espaces irreductibles

print(f"Calcul des dim(H_mu) pour n_up = {n_up}, n_down = {n_down}:\n")

dimH_total = 0

# Calcul pour chaque symetrie mu du groupe pour le bloc (N_e, S_z)
for irrep in group_coordinates:

    dimH = 0.0 + 0.0j    

    # Somme sur chaque element du groupe
    for gg, group_element in enumerate(group_coordinates):

        # Caractere d'un groupe abelien
        chi = 1.0 + 0.0j
        for ii in range(ng):
            chi *= np.exp((2j*np.pi*irrep[ii]*group_element[ii])/orbitLength[ii])

        # Caractère de l'espace de Fock
        chi_H = alpha_up[gg] * alpha_down[gg]

        # Dimension du bloc de symetrie mu
        dimH += chi*chi_H
    dimH /= G
    dimH_real = int(np.round(np.real(dimH)))

    # Dimension du bloc total (n_e, S_z)
    dimH_total += dimH_real

    print(f"irrep = {irrep} ==> dim(H_mu) = {dimH_real}")



## Verification

# Dimension combinatoire du bloc (N_e, S_z)
expected_dimension = comb(Ns, n_up)*comb(Ns, n_down)

print(f"\nSomme des dim(H_mu) = {dimH_total}")
print(f"Dimension totale attendue = {expected_dimension}")
