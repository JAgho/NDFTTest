using JLD2
using BenchmarkTools
using Statistics
using CSV
using DataFrames
using Printf

# -------------------------
# Config
# -------------------------

#in_fname  = "output/all_ndft_nufft_finufft_benchmarks.jld2"
in_fname = "output/shots_ndft_nufft_finufft_benchmarks.jld2"
out_csv   = "output/realistic_admm_walltimes.csv"


# cases = [
#     (shots=25,  J=20,  Z=60),
#     (shots=100, J=80,  Z=100),
#     (shots=100, J=120, Z=160),
#     (shots=200, J=100, Z=160),
#     (shots=400, J=200, Z=160),
# ]

cases = [
    (shots=25,  J=20,  Z=60),
    (shots=100, J=20,  Z=160),
    (shots=100, J=100, Z=60),
    (shots=200, J=100, Z=160),
    (shots=400, J=100, Z=160),
]

# 5 outer iterations × 10 inner iterations.
# Assume each inner iteration uses one forward and one adjoint.
n_outer = 5
n_inner = 10

n_forward = n_outer * n_inner
n_adjoint = n_outer * n_inner
n_total_apps = n_forward + n_adjoint

methods = [
    ("nfft_cpu",    "NFFT CPU"),
    ("ndft_cpu",    "NDFT CPU"),
    ("ndft_gpu",    "NDFT GPU"),
    ("finufft_cpu", "FINUFFT CPU"),
    ("finufft_gpu", "FINUFFT GPU"),
]

# -------------------------
# Helpers
# -------------------------

trial_time_ms(trial) = median(trial).time / 1e6

function load_results(fname)
    d = JLD2.load(fname)
    return haskey(d, "result_dict") ? d["result_dict"] : d
end

function get_trial(result_dict, shots, J, Z, benchkey)
    key = "shots=$(shots)_J=$(J)_Z=$(Z)"
    haskey(result_dict, key) || return nothing

    entry = result_dict[key]
    haskey(entry, "benchmarks") || return nothing

    b = entry["benchmarks"]
    haskey(b, benchkey) || return nothing

    tr = b[benchkey]
    tr === nothing && return nothing

    return tr
end

function get_time_ms(result_dict, shots, J, Z, benchkey)
    tr = get_trial(result_dict, shots, J, Z, benchkey)
    tr === nothing && return missing

    try
        return trial_time_ms(tr)
    catch err
        @warn "Could not read trial" shots J Z benchkey err
        return missing
    end
end

function fmt_missing(x; digits=3)
    ismissing(x) && return "missing"
    return @sprintf("%.*f", digits, x)
end

# -------------------------
# Build table
# -------------------------

result_dict = load_results(in_fname)

rows = DataFrame(
    shots = Int[],
    phase_encodes_per_shot = Int[],
    image_dimension = Int[],
    method_key = String[],
    method = String[],
    forward_ms = Union{Missing,Float64}[],
    adjoint_ms = Union{Missing,Float64}[],
    n_forward = Int[],
    n_adjoint = Int[],
    total_applications = Int[],
    walltime_forward_s = Union{Missing,Float64}[],
    walltime_adjoint_s = Union{Missing,Float64}[],
    walltime_total_s = Union{Missing,Float64}[],
    walltime_total_min = Union{Missing,Float64}[],
)

for case in cases
    shots, J, Z = case.shots, case.J, case.Z

    for (prefix, label) in methods
        fwd_ms = get_time_ms(result_dict, shots, J, Z, "$(prefix)_forward")
        adj_ms = get_time_ms(result_dict, shots, J, Z, "$(prefix)_adjoint")

        wall_fwd_s = ismissing(fwd_ms) ? missing : n_forward * fwd_ms / 1000
        wall_adj_s = ismissing(adj_ms) ? missing : n_adjoint * adj_ms / 1000

        wall_total_s =
            (ismissing(wall_fwd_s) || ismissing(wall_adj_s)) ?
            missing :
            wall_fwd_s + wall_adj_s

        wall_total_min =
            ismissing(wall_total_s) ? missing : wall_total_s / 60

        push!(rows, (
            shots,
            J,
            Z,
            prefix,
            label,
            fwd_ms,
            adj_ms,
            n_forward,
            n_adjoint,
            n_total_apps,
            wall_fwd_s,
            wall_adj_s,
            wall_total_s,
            wall_total_min,
        ))
    end
end

CSV.write(out_csv, rows)

println("Saved realistic wall-time table to: $out_csv")
println()
println("Assumed workload:")
println("  outer iterations: $n_outer")
println("  inner iterations: $n_inner")
println("  forward applications: $n_forward")
println("  adjoint applications: $n_adjoint")
println("  total operator applications: $n_total_apps")
println()

show(rows; allrows=true, allcols=true)
println()