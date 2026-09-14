import itertools
import numpy as np
from math import comb
from copy import deepcopy

np.set_printoptions(precision=3, linewidth=150, suppress=True)

## Entree

generator = np.array([[1,2,3,0],[0,3,2,1]])
#generator = np.array([[1,0,3,2],[2,3,0,1]])
#generator = np.array([[3,4,5,0,1,2],[1,2,0,4,5,3]])
#generator = np.array([[3,1,2,0],[0,2,1,3]])
#generator = np.array([[0,4,8,12,1,5,9,13,2,6,10,14,3,7,11,15],[15,11,7,3,14,10,6,2,13,9,5,1,12,8,4,0]])
#generator = np.array([[12,8,4,0,13,9,5,1,14,10,6,2,15,11,7,3]])
#generator = np.array([[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0]])
#generator = np.array([[1,2,3,0]])
#generator = np.array([[1,2,0]])
#generator = np.array([[1,0,3,2],[2,3,0,1]])
#generator = np.array([[0,2,1,3],[3,1,2,0]])
#generator = np.array([[1,2,3,0]])

# Parametres du systeme
N_e = 4
S_z = 0

# Parametres du sous-espace de Fock
n_up = (N_e + S_z) // 2
n_down = (N_e - S_z) // 2

ng, Ns = generator.shape
#print(f'N_sites == Ns = {Ns}')
#print(f'N_generators == ng = {ng}')



## Verification des parametres d'entree

# Parametres physiquement possibles
assert (N_e + S_z) % 2 == 0
assert n_up <= Ns
assert n_down <= Ns

assert np.issubdtype(generator.dtype, np.integer), 'numbers must be integers'

# Coherence des generateurs
for ii in range(ng):
    assert Ns == len(np.unique(generator[ii, :])), 'numbers must appear only once'
    for jj in range(Ns):
        assert generator[ii, jj] < Ns
        assert generator[ii, jj] >= 0



## Fonctions de permutation

def perm_compose(p, q):
    """
    Retourne le tuple de la permutation composee 
    de p et q; applique la permutation q, puis
    la permutation p
    """

    return tuple(p[q[i]] for i in range(len(p)))

def perm_inverse(p):
    """
    Retourne le tuple de la permutation inverse
    p**-1
    """

    inv = np.zeros(len(p), dtype=int)
    for i, pi in enumerate(p):
        inv[pi] = i
    return tuple(inv)



## Elements du groupe et taille du groupe

# Transformation des generateurs et de l'identite en tuple
gens = [tuple(int(x) for x in generator[i]) for i in range(ng)]
identity = tuple(range(Ns))

# Recherche des elements d'un groupe non abelien
group_elems = {identity}
el = [identity]    # initialisation
while el:    # tant que tous les elements ne sont pas trouves
    new_el = []
    for g in el:
        
        # Application du generateur a tous les nouveaux elements
        for gen in gens:
            h = perm_compose(g, gen)

            # Ajout si nouvel element
            if h not in group_elems:
                group_elems.add(h)
                new_el.append(h)

    # Nouveaux elements
    el = new_el

group_elems = sorted(group_elems)
G = len(group_elems)
index = {g: i for i, g in enumerate(group_elems)}
#print(f'\n|G| = {G}')



## Classes de conjugaison

visited = np.zeros(G, dtype=bool)
classes = []
for i, g in enumerate(group_elems):

    # Une classe par element du groupe
    if visited[i]:
        continue

    # Classe definie par xgx**-1
    cls = set()
    for x in group_elems:
        xg = perm_compose(perm_compose(x, g), perm_inverse(x))
        cls.add(xg)
    idxs = sorted(index[c] for c in cls)    # groupes associes
    for idx in idxs:
        visited[idx] = True    # marque chaque groupe de la classe
    classes.append(idxs)

# Taille et elements des classes
k = len(classes)
cl = np.zeros(G, dtype=int)
for ci, idxs in enumerate(classes):
    for idx in idxs:
        cl[idx] = ci
class_sizes = [len(c) for c in classes]
class_reps = [group_elems[c[0]] for c in classes]    # representant de classe
elems_by_class = [[group_elems[idx] for idx in idxs] for idxs in classes]
#print(f"Nombre de classes de conjugaison : {k}")
#print(f"Tailles des classes : {class_sizes}")



## Table des caracteres des representations irreductibles

# Table d'action des representants de groupe
a = np.zeros((k, k, k), dtype=np.int64)
for i in range(k):
    Ci = elems_by_class[i]    # classe de depart (i)
    for l in range(k):
        gl = class_reps[l]    # classe de composition (l)
        for x in Ci:
            y = perm_compose(perm_inverse(x), gl)
            j = cl[index[y]]    # classe d'arrivee (j)
            a[i, j, l] += 1

# Creation d'une matrice aleatoire M
M_list = [a[i, :, :].astype(float) for i in range(k)]
rng = np.random.default_rng(0)
coeffs = rng.normal(size=k)
M = sum(c * Mi for c, Mi in zip(coeffs, M_list))

# Diagonalisation de M
eigvals, eigvecs = np.linalg.eig(M)

# Creation de la table des caracteres irreductibles
id_class = cl[index[identity]]
char_table = np.zeros((k, k), dtype=complex)
irrep_dims = np.zeros(k)
for mu in range(k):

    # Calcul des caracteres irreductibles normalises
    v = eigvecs[:, mu]
    jnz = np.argmax(np.abs(v))
    ratios = np.zeros(k, dtype=complex)
    for i in range(k):
        Miv = M_list[i] @ v
        omega_i = Miv[jnz] / v[jnz]
        ratios[i] = omega_i / class_sizes[i]
    
    # Dimension de la representation mu
    n_mu_sq = G/np.sum(np.array(class_sizes)*(np.abs(ratios)**2))
    n_mu = int(round(np.sqrt(n_mu_sq.real)))
    irrep_dims[mu] = n_mu

    # Caracteres de la representation mu
    chi_mu = n_mu * ratios
    phase = chi_mu[id_class] / abs(chi_mu[id_class])
    chi_mu = chi_mu / phase

    # Ecriture de la table des caracteres
    char_table[mu, :] = chi_mu

#print(f"\nDimensions des irreps (n_mu) : {irrep_dims.astype(int)}")
#print("\nTable des caracteres :")
#print(np.round(char_table, 3))



## Cycles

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



## Alpha_g (n)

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

    # Polynome de longueur Ns + 1
    if len(poly) < Ns + 1:
        poly = np.concatenate([poly, np.zeros(Ns + 1 - len(poly))])

    return np.real_if_close(poly)



## Caracteres de l'espace de Fock

alpha_up = np.zeros(k)
alpha_down = np.zeros(k)

for gg, perm in enumerate(class_reps):

    # Creation de la fonction generatrice
    perm = class_reps[gg]
    cycles = cycle_lengths(perm)
    poly = alpha_g(cycles, Ns)

    # Coefficient du terme en t**n_up et t**n_down
    alpha_up[gg] = poly[n_up]
    alpha_down[gg] = poly[n_down]



## Dimensions des sous-espaces irreductibles

print(f"Calcul des dim(H_mu) pour n_up = {n_up}, n_down = {n_down}:\n")

dimH_total = 0

# Calcul pour chaque symetrie mu du groupe pour le bloc (N_e, S_z)
for mu in range(k):
    dimH = 0.0 + 0.0j

    # Somme sur chaque element de la classe de conjugaison
    for ci in range(k):

        # Caractere du groupe non abelien
        chi = np.conj(char_table[mu, ci])

        # Caractere de l'espace de Fock
        chi_H = alpha_up[ci] * alpha_down[ci]

        # Dimension du bloc de symetrie mu
        dimH += class_sizes[ci]*chi*chi_H
    dimH = dimH / G
    dimH_real = int(round(np.real(dimH)))

    # Dimension du bloc total (N_e, S_z)
    n_mu = int(irrep_dims[mu])
    dimH_total += n_mu * dimH_real

    print(f"mu = {mu}  (n_mu = {n_mu}) ==> dim(H_mu) = {dimH_real}")



## Verification

# Dimension combinatoire du bloc (N_e, S_z)
expected_dimension = comb(Ns, n_up)*comb(Ns, n_down)

print(f"\nSomme ponderee des dim(H_mu) = {dimH_total}")
print(f"Dimension totale attendue = {expected_dimension}")
