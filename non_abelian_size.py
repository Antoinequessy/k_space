import itertools
import numpy as np
from math import comb
from copy import deepcopy

np.set_printoptions(precision=3, linewidth=150, suppress=True)

####################################################
#generator = np.array([[1, 2, 3, 0], [0, 3, 2, 1]])
#generator = np.array([[1, 0, 3, 2], [2, 3, 0, 1]])
#generator = np.array([[3,4,5,0,1,2],[1,2,0,4,5,3]])
#generator = np.array([[3,1,2,0],[0,2,1,3]])
#generator = np.array([[0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15], [15, 11, 7, 3, 14, 10, 6, 2, 13, 9, 5, 1, 12, 8, 4, 0]])
#generator = np.array([[12, 8, 4, 0, 13, 9, 5, 1, 14, 10, 6, 2, 15, 11, 7, 3]])
#generator = np.array([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0]])
#generator = np.array([[1,2,3,0]])
#generator = np.array([[1,2,0]])
#generator = np.array([[1,0,3,2],[2,3,0,1]])
#generator = np.array([[0, 2, 1, 3], [3, 1, 2, 0]])
generator = np.array([[1, 2, 3, 0]])

N_e = 4
S_z = 0
####################################################


n_up = (N_e + S_z) // 2
n_down = (N_e - S_z) // 2


ng, Ns = generator.shape
print(f'N_sites == Ns = {Ns}')
print(f'N_generators == ng = {ng}')

assert np.issubdtype(generator.dtype, np.integer), 'numbers must be integers'
for ii in range(ng):
    assert Ns == len(np.unique(generator[ii, :])), 'numbers must appear only once'
    for jj in range(Ns):
        assert generator[ii, jj] < Ns
        assert generator[ii, jj] >= 0


def perm_compose(p, q):
    """ (p o q)(i) = p(q(i))  -- correspond a R_p @ R_q """
    return tuple(p[q[i]] for i in range(len(p)))

def perm_inverse(p):
    inv = [0] * len(p)
    for i, pi in enumerate(p):
        inv[pi] = i
    return tuple(inv)

def perm_to_matrix(p):
    Ns = len(p)
    R = np.zeros((Ns, Ns), dtype=int)
    for jj in range(Ns):
        R[p[jj], jj] = 1
    return R

gens = [tuple(int(x) for x in generator[i]) for i in range(ng)]
identity = tuple(range(Ns))


group_elems = {identity}
frontier = [identity]
while frontier:
    new_frontier = []
    for g in frontier:
        for s in gens:
            h = perm_compose(g, s)
            if h not in group_elems:
                group_elems.add(h)
                new_frontier.append(h)
    frontier = new_frontier

group_elems = sorted(group_elems)
G = len(group_elems)
index_of = {g: i for i, g in enumerate(group_elems)}
print(f'\n|G| = {G}')


visited = [False] * G
classes = []
for i, g in enumerate(group_elems):
    if visited[i]:
        continue
    cls = set()
    for x in group_elems:
        xg = perm_compose(perm_compose(x, g), perm_inverse(x))
        cls.add(xg)
    idxs = sorted(index_of[c] for c in cls)
    for idx in idxs:
        visited[idx] = True
    classes.append(idxs)

k = len(classes)
class_of = [None] * G
for ci, idxs in enumerate(classes):
    for idx in idxs:
        class_of[idx] = ci
class_sizes = [len(c) for c in classes]
class_reps = [group_elems[c[0]] for c in classes]
print(f'nombre de classes de conjugaison (= nombre d\'irreps) k = {k}')
print('tailles des classes :', class_sizes)


elems_by_class = [[group_elems[idx] for idx in idxs] for idxs in classes]

# a[i,j,l] = #{(x,y) : x in C_i, y in C_j, xy = g_l}  (g_l = representant de la classe l)
a = np.zeros((k, k, k), dtype=np.int64)
for i in range(k):
    Ci = elems_by_class[i]
    for l in range(k):
        gl = class_reps[l]
        for x in Ci:
            y = perm_compose(perm_inverse(x), gl)
            j = class_of[index_of[y]]
            a[i, j, l] += 1

# M_i = matrice (k x k) de la multiplication a gauche par la somme de classe K_i
M_list = [a[i, :, :].astype(float) for i in range(k)]

rng = np.random.default_rng(0)
coeffs = rng.normal(size=k)
M = sum(c * Mi for c, Mi in zip(coeffs, M_list))

eigvals, eigvecs = np.linalg.eig(M)

id_class = class_of[index_of[identity]]

char_table = np.zeros((k, k), dtype=complex)
irrep_dims = np.zeros(k)

for mu in range(k):
    v = eigvecs[:, mu]
    jnz = np.argmax(np.abs(v))
    ratios = np.zeros(k, dtype=complex)
    for i in range(k):
        Miv = M_list[i] @ v
        omega_i = Miv[jnz] / v[jnz]
        ratios[i] = omega_i / class_sizes[i]

    n_mu_sq = G / np.sum(np.array(class_sizes) * np.abs(ratios) ** 2)
    n_mu = int(round(np.sqrt(n_mu_sq.real)))
    irrep_dims[mu] = n_mu
    chi_mu = n_mu * ratios

    phase = chi_mu[id_class] / abs(chi_mu[id_class])
    chi_mu = chi_mu / phase
    char_table[mu, :] = chi_mu

print('\nDimensions des irreps (n_mu) :', irrep_dims.astype(int))
print('Verification Sum n_mu^2 =', int(round(np.sum(irrep_dims ** 2))), ' (doit valoir |G| =', G, ')')

print('\nTable des caracteres (lignes = irreps, colonnes = classes) :')
print(np.round(char_table, 3))


def cycle_lengths_from_perm(perm):
    """Longueurs des cycles d'une permutation (tuple)."""
    n = len(perm)
    visited = [False] * n
    lengths = []
    for start in range(n):
        if visited[start]:
            continue
        length = 0
        jj = start
        while not visited[jj]:
            visited[jj] = True
            jj = perm[jj]
            length += 1
        lengths.append(length)
    return lengths

def alpha_g_all_n(cycle_lens, Ns):
    """
    F(t) = prod_cycles (1 - (-t)^l),   alpha_g(n) = [t^n] F(t)
    """
    poly = np.array([1.0])
    for l in cycle_lens:
        factor = np.zeros(l + 1)
        factor[0] = 1.0
        factor[l] = -((-1) ** l)
        poly = np.convolve(poly, factor)
    if len(poly) < Ns + 1:
        poly = np.concatenate([poly, np.zeros(Ns + 1 - len(poly))])
    return np.real_if_close(poly)

alpha_up_class = np.zeros(k)
alpha_down_class = np.zeros(k)
for ci in range(k):
    rep = class_reps[ci]
    cyc = cycle_lengths_from_perm(rep)
    poly = alpha_g_all_n(cyc, Ns)
    alpha_up_class[ci] = poly[n_up] if n_up <= Ns else 0.0
    alpha_down_class[ci] = poly[n_down] if n_down <= Ns else 0.0


print(f'\nCalcul de dim(H_mu) pour n_up = {n_up}, n_down = {n_down} : \n')
weighted_total = 0
for mu in range(k):
    dimH = 0.0 + 0.0j
    for ci in range(k):
        dimH += class_sizes[ci] * np.conj(char_table[mu, ci]) * alpha_up_class[ci] * alpha_down_class[ci]
    dimH = dimH / G
    dimH_real = int(round(np.real(dimH)))
    n_mu = int(irrep_dims[mu])
    weighted_total += n_mu * dimH_real
    print(f'irrep mu={mu}  (n_mu = {n_mu}) : dim(H_mu) = {dimH_real}   '
          f'(residu imaginaire = {np.imag(dimH):.2e})')

print(f'\nSomme ponderee Sum_mu n_mu * dim(H_mu) = {weighted_total}')
print(f'Dimension totale attendue C(Ns,n_up)*C(Ns,n_down) = {comb(Ns, n_up) * comb(Ns, n_down)}')
