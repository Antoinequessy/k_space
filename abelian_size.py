import itertools
import numpy as np
from copy import deepcopy
np.set_printoptions(precision=3, linewidth=150, suppress=True)

####################################################
#generator = np.array([[1, 0, 3, 2], [2, 3, 0, 1]])
#generator = np.array([[3,4,5,0,1,2],[1,2,0,4,5,3]])
#generator = np.array([[3,1,2,0],[0,2,1,3]])
generator = np.array([[0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15], [15, 11, 7, 3, 14, 10, 6, 2, 13, 9, 5, 1, 12, 8, 4, 0]])
#generator = np.array([[12, 8, 4, 0, 13, 9, 5, 1, 14, 10, 6, 2, 15, 11, 7, 3]])
#generator = np.array([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0]])
#generator = np.array([[1,2,3,0]])
#generator = np.array([[1,2,0]])
#generator = np.array([[1,0,3,2],[2,3,0,1]])

N_e = 16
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

for i1 in range(0, ng):
    for i2 in range(0, ng):
        for jj in range(0, Ns):
            assert generator[i1, generator[i2, jj]] == generator[i2, generator[i1, jj]], 'generators must define an abelian group'

R_gen_list = []
for ii in range(0, ng):
    sym = deepcopy(generator[ii, :])
    R_gen = np.zeros((Ns, Ns), dtype=int)
    for jj in range(Ns):
        R_gen[sym[jj], jj] = 1
    R_gen_list.append(R_gen)

orbitLength = []
for ii in range(0, ng):
    sym = deepcopy(generator[ii, :])
    for kk in range(0, Ns):
        equal = True
        for jj in range(0, Ns):
            sym[jj] = generator[ii, sym[jj]]
            if sym[jj] != jj:
                equal = False
        if equal == True:
            orbitLength.append(kk + 2)
            break

print('\norbit length: ', orbitLength)
orbits = [range(x) for x in orbitLength]
irrep_list = list(itertools.product(*orbits))
print(irrep_list)
G = len(irrep_list)

print('\nsymmetries:')
R_list = []
for gg in range(G):
    irrep_tuple = irrep_list[gg]
    R = np.identity(Ns)
    for ii, gen_number in enumerate(irrep_tuple):
        for it in range(gen_number):
            R = R @ R_gen_list[ii]
    R = R.astype(np.int32)
    print(f"R{irrep_list[gg]} =\n{R}\n")
    R_list.append(R)

print('\nprojectors on irrep:')
proj_list = []
has_complex = (np.array(orbitLength) > 2).any()
for irrep_num in range(G):
    if has_complex:
        proj = np.zeros((Ns, Ns), dtype=complex)
    else:
        proj = np.zeros((Ns, Ns), dtype=float)
    irrep_tuple = irrep_list[irrep_num]
    for gg in range(G):
        sym_number = irrep_list[gg]
        cte1 = 2.j * np.pi
        chi = 1.
        for ii, gen_number in enumerate(irrep_tuple):
            chi = chi * np.exp(cte1 * sym_number[ii] * gen_number / orbitLength[ii])
        if not (has_complex):
            chi = chi.real
        proj += chi * R_list[gg]
    print(f"{G} * P{irrep_list[irrep_num]} =\n{proj}\n")
    proj_list.append((1. / G) * proj)

print('\n\nverdict (dimension du sous-espace invariant a 1 particule):')
for irrep_num in range(G):
    r_mu = np.real(np.round(proj_list[irrep_num].trace()))
    irrep_tuple = irrep_list[irrep_num]
    print(f'irrep : {irrep_tuple}, multiplicity = %d' % r_mu)


def cycle_lengths_from_perm(perm):
    """Retourne la liste des longueurs de cycles d'une permutation (array 1D)."""
    n = len(perm)
    visited = np.zeros(n, dtype=bool)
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
    Calcule alpha_g(n) pour tout n de 0 a Ns, a partir des longueurs de cycles
    de la permutation representant g dans l'espace des sites.
    Utilise F(t) = prod_cycles (1 - (-t)^l),  alpha_g(n) = [t^n] F(t)
    (equivalent a l'eq. \ref{eq: fock_character} mais construit directement
    par convolution polynomiale, sans regrouper les cycles par multiplicite m_l).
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



alpha_up = np.zeros(G)
alpha_down = np.zeros(G)
for gg in range(G):
    perm = R_list[gg].argmax(axis=0)
    cyc = cycle_lengths_from_perm(perm)
    poly = alpha_g_all_n(cyc, Ns)
    alpha_up[gg] = poly[n_up] if n_up <= Ns else 0.0
    alpha_down[gg] = poly[n_down] if n_down <= Ns else 0.0

print(f'\n\nCalcul de dim(H_mu) pour n_up = {n_up}, n_down = {n_down}:')
dimH_total = 0
for irrep_num in range(G):
    irrep_tuple = irrep_list[irrep_num]
    dimH = 0.0 + 0.0j if has_complex else 0.0
    for gg in range(G):
        sym_number = irrep_list[gg]
        cte1 = 2.j * np.pi
        chi = 1.
        for ii, gen_number in enumerate(irrep_tuple):
            chi = chi * np.exp(cte1 * sym_number[ii] * gen_number / orbitLength[ii])
        if not has_complex:
            chi = chi.real
        dimH += chi * alpha_up[gg] * alpha_down[gg]
    dimH = dimH / G
    dimH_real = int(np.round(np.real(dimH)))
    dimH_total += dimH_real
    print(f'irrep : {irrep_tuple}, dim(H_mu) = {dimH_real}')

from math import comb
print(f'\nSomme des dim(H_mu) = {dimH_total}')
print(f'Dimension totale attendue C(Ns, n_up)*C(Ns, n_down) = {comb(Ns, n_up) * comb(Ns, n_down)}')
