#include <itensor/all.h>
#include <complex>
#include <vector>

using namespace itensor;

// --- THE STABILIZED THEORY HELPER ---
std::complex<double> measureAnyonic(MPS& psi, const SiteSet& sites, int i, int j, double theta) {
    if(i == j) {
        psi.position(i); // This ensures the environment contracts to 1.0
        auto res = psi(i) * sites.op("N", i) * dag(prime(psi(i), "Site"));
        return eltC(res);
    }

    int start = std::min(i, j);
    int end = std::max(i, j);
    auto phase = std::exp(std::complex<double>(0, theta));

    // 1. Move gauge center and NORMALIZE
    psi.position(start);
    psi.normalize(); 

    // 2. Build the Initial Environment (Left part of the chain)
    // In canonical form at 'start', everything to the left contracts to Identity
    ITensor env = psi(start);
    auto op_start = (i < j) ? sites.op("A", start) : sites.op("Adag", start);
    env *= op_start;
    env *= dag(prime(psi(start), "Site"));

    // 3. Contract through the String sites
    for(int m = start + 1; m < end; ++m) {
        auto S = sites.op("Id", m) + (phase - 1.0) * sites.op("N", m);
        env *= psi(m);
        env *= S;
        env *= dag(prime(psi(m), "Site"));
    }

    // 4. Contract the final site
    auto op_end = (i < j) ? sites.op("Adag", end) : sites.op("A", end);
    env *= psi(end);
    env *= op_end;
    env *= dag(prime(psi(end), "Site"));

    // 5. The "Safety Valve": Contract with the rest of the chain
    // In a perfectly gauged MPS, this isn't needed, but it stops the 10^34
    for(int m = end + 1; m <= psi.length(); ++m) {
        env *= psi(m);
        env *= dag(prime(psi(m), "Site"));
    }

    return eltC(env);
}

int main() {
    int L = 40;
    int N = 10;
    double theta = 0.45 * M_PI; // Anyon phase

    auto sites = Boson(L, {"MaxOcc", 1, "ConserveQNs", false});

    auto ampo = AutoMPO(sites);
    for(int i = 1; i < L; ++i) {
        ampo += -1.0, "Adag", i, "A", i+1;
        ampo += -1.0, "Adag", i+1, "A", i;
    }
    auto H = toMPO(ampo);

    auto state = InitState(sites);
    int p = N;
    for(int i = 1; i <= L; ++i) {
        if(i > 15 && p > 0) { state.set(i, "1"); p--; }
        else { state.set(i, "0"); }
    }
    auto psi = MPS(state);

    auto sweeps = Sweeps(10);
    sweeps.maxdim() = 10, 20, 50, 100, 200;
    sweeps.cutoff() = 1E-10;

    auto [energy, psi_gs] = dmrg(H, psi, sweeps, {"Quiet", true});

    // --- CORRELATION MATRIX ---
    std::vector<std::vector<std::complex<double>>> g(L, std::vector<std::complex<double>>(L));
    printfln("\nMeasuring g(i,j) for Anyon phase %f", theta);

    for(int i = 1; i <= L; ++i) {
        for(int j = 1; j <= L; ++j) {
            g[i-1][j-1] = measureAnyonic(psi_gs, sites, i, j, theta);
        }
    }

    // --- FOURIER TRANSFORM ---
    printfln("\nk/pi \t n(k)");
    std::complex<double> I(0, 1);
    for(double k = -M_PI; k <= M_PI; k += 0.2) {
        std::complex<double> nk = 0;
        for(int i = 0; i < L; ++i) {
            for(int j = 0; j < L; ++j) {
                // The theoretical definition of momentum occupation
                nk += std::exp(-I * k * (double)(i - j)) * g[i][j];
            }
        }
        // Normalization: nk.real() / L is standard for lattice, 
        // but the paper uses nk.real() / N to show per-particle distribution.
        printfln("%f \t %f", k/M_PI, nk.real() / (double)N);
    }

    return 0;
}
